"""Sweep TTT selection strength for the RoboInter contact bank on native NPU.

This is a bounded engineering sweep, not a LIBERO or robot success-rate study.
Each group starts from the same frozen checkpoint and the same initial LoRA
state, changes only how many contact-neighbour frames enter the TTT target
mask (and optionally how many training videos are used), then runs the normal
held-out/nonphase/action safety validation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
import traceback


@dataclass(frozen=True, slots=True)
class GroupSpec:
    name: str
    train_count: int
    steps: int
    contact_left: int
    contact_right: int
    mask_mode: str = "hard"
    soft_boundary_frames: int = 0
    center_offset: int = 0


DEFAULT_GROUPS = (
    GroupSpec("r1-k4-s3", 4, 3, 1, 2),
    GroupSpec("r1-k8-s3", 8, 3, 1, 2),
    GroupSpec("r1-k16-s3", 16, 3, 1, 2),
    GroupSpec("r1-k24-s3", 24, 3, 1, 2),
    GroupSpec("r2-k4-s3", 4, 3, 2, 3),
    GroupSpec("r2-k16-s3", 16, 3, 2, 3),
    GroupSpec("r3-k4-s3", 4, 3, 3, 4),
    GroupSpec("r3-k16-s3", 16, 3, 3, 4),
    GroupSpec("soft1-k16-s3", 16, 3, 1, 2, "soft", 1),
    GroupSpec("r2-k16-s6", 16, 6, 2, 3),
    GroupSpec("r3-k16-s6", 16, 6, 3, 4),
    GroupSpec("r1-k16-s6", 16, 6, 1, 2),
    GroupSpec("offsetm16-k16-s6", 16, 6, 2, 3, center_offset=-16),
    GroupSpec("offsetm32-k16-s6", 16, 6, 2, 3, center_offset=-32),
)


def _group_specs() -> tuple[GroupSpec, ...]:
    names = {group.name for group in DEFAULT_GROUPS}
    if len(names) != len(DEFAULT_GROUPS):
        raise ValueError("group names must be unique")
    for group in DEFAULT_GROUPS:
        if group.train_count <= 0 or group.steps <= 0:
            raise ValueError("group train_count and steps must be positive")
        if group.contact_left < 1 or group.contact_right < 1:
            raise ValueError("contact neighbourhood must include the contact frame")
        if group.contact_left > 4 or group.contact_right > 4:
            raise ValueError("contact neighbourhood must fit the fixed [c-4,c+4) window")
        if group.mask_mode not in {"hard", "soft"}:
            raise ValueError("unsupported mask mode")
        if group.mask_mode == "hard" and group.soft_boundary_frames:
            raise ValueError("hard masks cannot declare soft boundary frames")
        if not isinstance(group.center_offset, int) or isinstance(
            group.center_offset, bool
        ):
            raise ValueError("center_offset must be an integer")
    return DEFAULT_GROUPS


def _expanded_manifest(manifest, group: GroupSpec):
    """Return a derived manifest with only the contact target span relaxed."""

    from dataclasses import replace

    from metattt.memory import PhaseManifest, PhaseSpan, VideoRecord

    videos: list[VideoRecord] = []
    for video in manifest:
        contact_spans = video.spans_for("contact")
        if len(contact_spans) != 1:
            raise ValueError(f"{video.video_id}: expected exactly one contact span")
        source = contact_spans[0]
        contact_frame = source.metadata.get("contact_frame")
        if not isinstance(contact_frame, int) or isinstance(contact_frame, bool):
            raise ValueError(f"{video.video_id}: contact_frame metadata is required")
        center = contact_frame + group.center_offset
        start = max(0, center - group.contact_left)
        end = min(video.num_frames, center + group.contact_right)
        if start >= end:
            raise ValueError(f"{video.video_id}: empty expanded contact span")
        metadata = dict(source.metadata)
        metadata.update(
            {
                "selection_protocol": "derived_contact_neighbourhood",
                "source_contact_start_frame": source.start_frame,
                "source_contact_end_frame": source.end_frame,
                "target_center_offset": group.center_offset,
            }
        )
        span = PhaseSpan(
            phase_name="contact",
            start_frame=start,
            end_frame=end,
            confidence=source.confidence,
            metadata=metadata,
        )
        other_spans = tuple(
            existing
            for existing in video.phase_spans
            if existing.phase_name != "contact"
        )
        videos.append(replace(video, phase_spans=(span,) + other_spans))
    return PhaseManifest(videos)


def _window_config(group: GroupSpec):
    from metattt.data import PhaseWindowConfig

    # Keep the decoded input window fixed at [c-4,c+4). Expanding the target
    # span shifts the pre/post context counts by the same amount.
    pre = 4 - group.contact_left
    post = 4 - group.contact_right
    if pre < 0 or post < 0:
        raise ValueError("derived contact span exceeds the fixed input window")
    return PhaseWindowConfig(
        num_frames=8,
        pre_context_frames=pre,
        post_context_frames=post,
        mask_mode=group.mask_mode,
        soft_boundary_frames=group.soft_boundary_frames,
        short_video_policy="error",
    )


def _validate_transaction(transaction: dict, expected_steps: int) -> None:
    steps = (transaction.get("step_summary") or {}).get("steps") or []
    if len(steps) != expected_steps:
        raise RuntimeError("TTT did not complete the requested optimizer-step budget")
    for index, step in enumerate(steps, 1):
        if step.get("step") != index:
            raise RuntimeError("TTT step trace is not consecutive")
        for field in ("task_loss", "drift_loss", "total_loss", "gradient_norm"):
            value = step.get(field)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise RuntimeError(f"TTT trace contains invalid {field}")
        if step["gradient_norm"] < 0:
            raise RuntimeError("TTT gradient norm must not be negative")
    if not any(step["gradient_norm"] > 0 for step in steps):
        raise RuntimeError("TTT trace has no non-zero LoRA gradient")
    validation = transaction.get("validation")
    if not isinstance(validation, dict):
        raise RuntimeError("held-out/action validation was not performed")
    committed = transaction.get("committed")
    rolled_back = transaction.get("rolled_back")
    if not isinstance(committed, bool) or not isinstance(rolled_back, bool):
        raise RuntimeError("transaction outcome must contain booleans")
    if committed == rolled_back:
        raise RuntimeError("transaction must commit xor rollback")
    if validation.get("accepted") is not committed:
        raise RuntimeError("transaction outcome disagrees with validation")


def _action_metrics(before, after):
    import torch

    difference = _cpu_tensor(after) - _cpu_tensor(before)
    return {
        "rms": float(difference.square().mean().sqrt()),
        "max_abs": float(difference.abs().max()),
        "before_sha256": _tensor_sha256(before),
        "after_sha256": _tensor_sha256(after),
    }


def _cpu_tensor(tensor):
    import torch

    return torch.as_tensor(tensor).detach().to(
        device="cpu", dtype=torch.float32, copy=True
    ).contiguous()


def _tensor_sha256(tensor) -> str:
    import hashlib
    import numpy as np

    value = _cpu_tensor(tensor).numpy()
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--train-selection",
        default="related_train_selections.json",
        help="selection JSON relative to the active phase-bank directory",
    )
    parser.add_argument(
        "--phase-video-config",
        type=Path,
        default=None,
        help="override the phase-bank config (used by the v3 negative bank)",
    )
    parser.add_argument(
        "--train-count-override",
        type=int,
        default=None,
        help="override the selected group's training-video count",
    )
    parser.add_argument(
        "--groups",
        default="",
        help="comma-separated group names; empty runs the complete preset",
    )
    parser.add_argument(
        "--probe-source",
        choices=("train-first", "heldout-first"),
        default="train-first",
        help="fixed action-probe source; heldout-first is comparable across groups",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    preset = _group_specs()
    if args.groups:
        requested = tuple(item.strip() for item in args.groups.split(",") if item.strip())
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("--groups must contain unique non-empty names")
        by_name = {group.name: group for group in preset}
        missing = sorted(set(requested) - set(by_name))
        if missing:
            raise ValueError(f"unknown group names: {missing}")
        groups = tuple(by_name[name] for name in requested)
    else:
        groups = preset
    if args.train_count_override is not None:
        if args.train_count_override <= 0:
            raise ValueError("--train-count-override must be positive")
        from dataclasses import replace

        groups = tuple(
            replace(group, train_count=args.train_count_override) for group in groups
        )

    report = {
        "status": "STARTED",
        "run_kind": "robointer_contact_ttt_selection_sweep",
        "simulator_rollout": False,
        "success_rate_claim": False,
        "train_selection": args.train_selection,
        "phase_video_config": str(
            args.phase_video_config
            or project / "configs/robointer_contact_v1.yaml"
        ),
        "probe_source": args.probe_source,
        "groups": [asdict(group) for group in groups],
    }
    group_reports: list[dict] = []

    def save() -> None:
        report["group_reports"] = group_reports
        (args.output / "summary.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )

    save()
    try:
        import numpy as np
        import torch
        import torch_npu
        from PIL import Image
        from omegaconf import OmegaConf

        from metattt.adaptation import (
            AdapterStateManager,
            LoRAAdapterManager,
            PhaseSplitConfig,
            PhaseTTTAdapter,
            TTTOptimizerConfig,
            VLAJEPATTTRuntime,
            ValidationConfig,
            adapt_vla_jepa_condition_batches,
            build_ttt_optimizer,
            build_vla_jepa_ttt_runtime,
        )
        from metattt.data import PhaseVideoCollator, PhaseVideoDataset, build_phase_bank_decoder
        from metattt.evaluation.phase_bank_runtime import (
            load_fixed_source_split,
            resolve_phase_bank_runtime,
        )

        project = Path(__file__).resolve().parents[2]
        device = torch.device("npu:0")
        torch.npu.set_device(device)
        if not torch.npu.is_available():
            raise RuntimeError("NPU is not available")
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.npu.manual_seed_all(args.seed)

        spec = resolve_phase_bank_runtime(
            project_root=project,
            bank_dir=None,
            phase_video_config=(
                args.phase_video_config
                or project / "configs/robointer_contact_v1.yaml"
            ),
        )
        bank = spec.manifest_path.parent
        v3_selection = args.train_selection.endswith("_v3.json")
        train_selection_path = (bank / args.train_selection).resolve()
        if not train_selection_path.is_relative_to(bank.resolve()):
            raise ValueError("--train-selection escapes the phase-bank directory")
        if not train_selection_path.is_file():
            raise FileNotFoundError(train_selection_path)
        heldout_selection_path = bank / (
            "related_heldout_selections_v3.json"
            if v3_selection
            else "related_heldout_selections.json"
        )
        _, validation_selections = load_fixed_source_split(
            spec.manifest,
            train_selection_path,
            heldout_selection_path,
            train_count=1,
            validation_count=10,
        )
        decoder = build_phase_bank_decoder(
            spec.manifest,
            output_size=spec.decode_size,
            video_root=spec.video_root,
        )
        validation_window = _window_config(GroupSpec("validation", 1, 3, 1, 2))
        validation_dataset = PhaseVideoDataset(
            spec.manifest, validation_selections, decoder, validation_window
        )
        validation_collator = PhaseVideoCollator(tubelet_size=2)
        validation_batch = validation_collator(
            [validation_dataset[index] for index in range(len(validation_dataset))]
        )

        weights = args.model_root / "weights"
        runtime_path = args.model_root / "runtime_npu"
        runtime_path.mkdir(exist_ok=True)
        checkpoint_dir = runtime_path / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        source_runtime = weights / "runtime/VLA-JEPA-LIBERO"
        config = OmegaConf.load(source_runtime / "config.yaml")
        config.framework.qwenvl.base_vlm = str(weights / "Qwen3-VL-2B-Instruct")
        config.framework.qwenvl.attn_implementation = "eager"
        config.framework.qwenvl.device_map = "cpu"
        config.framework.vj2_model.base_encoder = str(weights / "vjepa2-vitl-fpc64-256")
        config.framework.vj2_model.attn_implementation = "eager"
        OmegaConf.save(config, runtime_path / "config.yaml")
        (runtime_path / "dataset_statistics.json").write_bytes(
            (source_runtime / "dataset_statistics.json").read_bytes()
        )
        checkpoint = checkpoint_dir / "VLA-JEPA-LIBERO.pt"
        source_checkpoint = weights / "VLA-JEPA/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt"
        if not checkpoint.exists():
            checkpoint.symlink_to(source_checkpoint)
        if checkpoint.resolve() != source_checkpoint.resolve():
            raise RuntimeError("runtime checkpoint does not resolve to the LIBERO checkpoint")

        from starVLA.model.framework.VLA_JEPA import VLA_JEPA  # noqa: F401
        from starVLA.model.framework.base_framework import baseframework

        report["status"] = "LOADING_MODEL"
        save()
        start = time.monotonic()
        model = baseframework.from_pretrained(str(checkpoint))
        model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        torch.npu.synchronize()
        report["model_load_seconds"] = time.monotonic() - start
        report["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())

        ttt_config = OmegaConf.load(project / "configs/metattt_adaptation.example.yaml")
        ttt_config.metattt.adaptation.max_steps = 3
        ttt_config.metattt.adaptation.learning_rate = args.learning_rate
        base_runtime = build_vla_jepa_ttt_runtime(model, ttt_config)
        adapters: LoRAAdapterManager = base_runtime.adapters
        baseline_adapter_state = adapters.adapter_state_dict()
        trainable = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if not trainable or not all(name.startswith("qwen_vl_interface.") for name in trainable):
            raise RuntimeError("unexpected TTT trainable parameter set")
        frozen = {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if name not in trainable
        }
        report["trainable_parameters"] = sum(
            parameter.numel() for parameter in trainable.values()
        )
        report["trainable_names"] = sorted(trainable)
        report["validation_protocol"] = {
            "target": "original_contact_span",
            "heldout_video_count": len(validation_batch.video_id),
            "heldout_token_mass_per_video": validation_batch.phase_token_mask.sum(dim=1).tolist(),
            "gate": {
                "min_phase_improvement": 0.0,
                "max_nonphase_degradation": 0.02,
                "max_action_drift": 0.10,
                "score_threshold": None,
            },
        }
        save()

        action_state = np.zeros(
            (1, 1, int(config.framework.action_model.state_dim)), dtype=np.float32
        )

        baseline_action_reference = None
        for group in groups:
            group_report = {
                "name": f"{Path(args.train_selection).stem}:{group.name}",
                "status": "STARTED",
                "spec": asdict(group),
                "derived_protocol": {
                    "contact_span": (
                        f"[contact_frame{group.center_offset:+d}-{group.contact_left},"
                        f"contact_frame{group.center_offset:+d}+{group.contact_right})"
                    ),
                    "input_window": (
                        f"[contact_frame{group.center_offset:+d}-4,"
                        f"contact_frame{group.center_offset:+d}+4)"
                    ),
                    "mask_mode": group.mask_mode,
                    "soft_boundary_frames": group.soft_boundary_frames,
                },
            }
            group_reports.append(group_report)
            save()
            try:
                adapters.load_adapter_state_dict(baseline_adapter_state)
                random.seed(args.seed)
                np.random.seed(args.seed)
                torch.manual_seed(args.seed)
                torch.npu.manual_seed_all(args.seed)

                train_selections, _ = load_fixed_source_split(
                    spec.manifest,
                    train_selection_path,
                    heldout_selection_path,
                    train_count=group.train_count,
                    validation_count=10,
                )
                derived_manifest = _expanded_manifest(spec.manifest, group)
                train_window = _window_config(group)
                train_dataset = PhaseVideoDataset(
                    derived_manifest, train_selections, decoder, train_window
                )
                train_batch = PhaseVideoCollator(tubelet_size=2)(
                    [train_dataset[index] for index in range(len(train_dataset))]
                )

                probe_batch = (
                    validation_batch
                    if args.probe_source == "heldout-first"
                    else train_batch
                )
                images = [
                    Image.fromarray(
                        probe_batch.video[0, view, 4].permute(1, 2, 0).numpy()
                    ).resize((224, 224))
                    for view in range(2)
                ]
                action_samples = []

                def action():
                    random.seed(args.seed)
                    np.random.seed(args.seed)
                    torch.manual_seed(args.seed)
                    torch.npu.manual_seed_all(args.seed)
                    with torch.inference_mode():
                        prediction = model.predict_action(
                            batch_images=[images],
                            instructions=[probe_batch.lang[0]],
                            state=action_state,
                        )
                    result = torch.as_tensor(
                        np.asarray(prediction["normalized_actions"], dtype=np.float32)
                    ).clone()
                    if not torch.isfinite(result).all():
                        raise RuntimeError("action probe produced NaN or Inf")
                    action_samples.append(result)
                    return result

                action_before = action()
                if baseline_action_reference is None:
                    baseline_action_reference = action_before.detach().clone()
                else:
                    baseline_delta = float(
                        (action_before - baseline_action_reference).abs().max().cpu()
                    )
                    group_report["baseline_action_delta_from_group0"] = baseline_delta
                    if baseline_delta > 1e-6:
                        raise RuntimeError(
                            "baseline action changed between independent groups"
                        )

                optimizer_config = TTTOptimizerConfig(
                    learning_rate=args.learning_rate,
                    max_steps=group.steps,
                    max_grad_norm=float(
                        ttt_config.metattt.adaptation.max_grad_norm
                    ),
                    weight_decay=float(
                        ttt_config.metattt.adaptation.weight_decay
                    ),
                    drift_weight=float(
                        ttt_config.metattt.adaptation.drift_weight
                    ),
                )
                optimizer = build_ttt_optimizer(adapters, optimizer_config)
                state = AdapterStateManager(adapters, optimizer)
                engine = PhaseTTTAdapter(
                    adapters, optimizer, state, optimizer_config
                )
                validation_config = ValidationConfig(
                    min_phase_improvement=0.0,
                    max_nonphase_degradation=0.02,
                    max_action_drift=0.10,
                    score_threshold=None,
                    nonphase_penalty=1.0,
                    action_penalty=1.0,
                )
                phase_split_config = PhaseSplitConfig(
                    validation_fraction=0.25,
                    strategy="uniform",
                    min_train_positions=1,
                    min_validation_positions=1,
                )
                runtime = VLAJEPATTTRuntime(
                    adapters=adapters,
                    optimizer=optimizer,
                    state=state,
                    engine=engine,
                    optimizer_config=optimizer_config,
                    validation_config=validation_config,
                    phase_split_config=phase_split_config,
                )
                group_report.update(
                    {
                        "status": "ADAPTING",
                        "train_video_ids": train_batch.video_id,
                        "train_video_count": len(train_batch.video_id),
                        "train_video_shape": list(train_batch.video.shape),
                        "train_token_mass_per_video": train_batch.phase_token_mask.sum(
                            dim=1
                        ).tolist(),
                        "train_total_token_mass": float(
                            train_batch.phase_token_mask.sum().cpu()
                        ),
                        "train_mask": train_batch.phase_token_mask.tolist(),
                    }
                )
                save()
                start = time.monotonic()
                result = adapt_vla_jepa_condition_batches(
                    runtime,
                    model,
                    train_batch,
                    validation_batch,
                    episode_id=f"sweep-{group.name}",
                    action_closure=action,
                )
                torch.npu.synchronize()
                group_report["adapt_seconds"] = time.monotonic() - start
                action_after = action()
                group_report.update(
                    {
                        "baseline_phase_loss": result.baseline_phase_loss,
                        "baseline_nonphase_loss": result.baseline_nonphase_loss,
                        "transaction": asdict(result.transaction),
                        "action_effect": _action_metrics(action_before, action_after),
                        "max_action_change_during_transaction": max(
                            float((sample - action_before).abs().max().cpu())
                            for sample in action_samples
                        ),
                        "max_adapter_change_after_transaction": max(
                            float(
                                (
                                    _cpu_tensor(parameter)
                                    - _cpu_tensor(baseline_adapter_state[name])
                                )
                                .abs()
                                .max()
                            )
                            for name, parameter in trainable.items()
                        ),
                        "npu_peak_bytes": int(torch.npu.max_memory_allocated()),
                    }
                )
                _validate_transaction(
                    group_report["transaction"], expected_steps=group.steps
                )
                torch.save(
                    {
                        "group": asdict(group),
                        "adapter_parameters": {
                            name: parameter.detach().cpu()
                            for name, parameter in trainable.items()
                        },
                        "committed": result.transaction.committed,
                    },
                    args.output / f"{group.name}.adapter_state.pt",
                )
                group_report["status"] = "COMPLETE"
            except Exception as error:
                group_report.update(
                    {
                        "status": "FAILED",
                        "error": repr(error),
                        "traceback": traceback.format_exc(),
                    }
                )
                save()
                raise
            finally:
                adapters.load_adapter_state_dict(baseline_adapter_state)
            group_report["npu_peak_bytes_after_reset"] = int(
                torch.npu.max_memory_allocated()
            )
            save()

        changed_frozen = [
            name
            for name, parameter in model.named_parameters()
            if name in frozen and not torch.equal(parameter.detach().cpu(), frozen[name])
        ]
        report["frozen_parameters_changed"] = changed_frozen
        if changed_frozen:
            raise RuntimeError(f"frozen parameters changed: {changed_frozen[:10]}")
        report["status"] = "COMPLETE"
        save()
    except BaseException as error:
        report.update(
            {
                "status": "FAILED",
                "error": repr(error),
                "traceback": traceback.format_exc(),
            }
        )
        save()
        raise


if __name__ == "__main__":
    main()
