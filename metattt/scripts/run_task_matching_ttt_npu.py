"""Run paired task-matched vs mismatched TTT for one held-out video."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

from metattt.scripts.explore_robointer_gradients_npu import (
    _batch_for,
    _cpu_tensor,
)
from metattt.scripts.sweep_robointer_npu import (
    GroupSpec,
    _expanded_manifest,
    _validate_transaction,
)


def _action_metrics(before, after):
    difference = _cpu_tensor(after) - _cpu_tensor(before)
    return {
        "rms": float(difference.square().mean().sqrt()),
        "max_abs": float(difference.abs().max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heldout-id", required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    report = {
        "status": "STARTED",
        "run_kind": "robointer_task_matching_paired_ttt",
        "heldout_id": args.heldout_id,
        "seed": args.seed,
        "conditions": {},
    }

    def save() -> None:
        (args.output / "report.json").write_text(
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
            PhaseSplitConfig,
            PhaseTTTAdapter,
            TTTOptimizerConfig,
            VLAJEPATTTRuntime,
            ValidationConfig,
            adapt_vla_jepa_condition_batches,
            build_ttt_optimizer,
            build_vla_jepa_ttt_runtime,
        )
        from metattt.data import (
            load_phase_selections,
            build_phase_bank_decoder,
        )
        from metattt.evaluation.phase_bank_runtime import resolve_phase_bank_runtime

        project = Path(__file__).resolve().parents[2]
        device = torch.device("npu:0")
        torch.npu.set_device(device)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.npu.manual_seed_all(args.seed)

        spec = resolve_phase_bank_runtime(
            project_root=project,
            bank_dir=None,
            phase_video_config=project / "configs/robointer_contact_v1.yaml",
        )
        bank = spec.manifest_path.parent
        group = GroupSpec("task-matching-paired", 16, 6, 2, 3)
        train_manifest = _expanded_manifest(spec.manifest, group)
        validation_group = GroupSpec("validation", 1, 6, 1, 2)
        decoder = build_phase_bank_decoder(
            spec.manifest,
            output_size=spec.decode_size,
            video_root=spec.video_root,
        )
        train = load_phase_selections(bank / "related_train_selections.json")
        heldout = load_phase_selections(bank / "related_heldout_selections.json")
        selected_heldout = next(
            (item for item in heldout if item.video_id == args.heldout_id), None
        )
        if selected_heldout is None:
            raise ValueError(f"unknown heldout id: {args.heldout_id}")
        instruction_by_video = {
            video.video_id: video.instruction for video in spec.manifest
        }
        instruction = instruction_by_video[args.heldout_id]
        matched = [
            item
            for item in train
            if instruction_by_video[item.video_id] == instruction
        ]
        other = [
            item
            for item in train
            if instruction_by_video[item.video_id] != instruction
        ]
        count = min(7, len(matched))
        mismatched = random.Random(args.seed * 1000 + heldout.index(selected_heldout)).sample(
            other, count
        )
        conditions = {
            "matched": matched[:count],
            "mismatched": mismatched,
            "fixed_prefix": train[:count],
        }
        report["instruction"] = instruction
        report["condition_video_ids"] = {
            name: [item.video_id for item in selections]
            for name, selections in conditions.items()
        }
        save()

        weights = args.model_root / "weights"
        runtime_path = args.model_root / "runtime_npu"
        runtime_path.mkdir(parents=True, exist_ok=True)
        source_runtime = weights / "runtime/VLA-JEPA-LIBERO"
        checkpoint_dir = runtime_path / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        checkpoint = checkpoint_dir / "VLA-JEPA-LIBERO.pt"
        source_checkpoint = weights / "VLA-JEPA/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt"
        if not checkpoint.exists():
            checkpoint.symlink_to(source_checkpoint)
        checkpoint_config = OmegaConf.load(source_runtime / "config.yaml")
        checkpoint_config.framework.qwenvl.base_vlm = str(
            weights / "Qwen3-VL-2B-Instruct"
        )
        checkpoint_config.framework.qwenvl.attn_implementation = "eager"
        checkpoint_config.framework.qwenvl.device_map = "cpu"
        checkpoint_config.framework.vj2_model.base_encoder = str(
            weights / "vjepa2-vitl-fpc64-256"
        )
        checkpoint_config.framework.vj2_model.attn_implementation = "eager"
        OmegaConf.save(checkpoint_config, runtime_path / "config.yaml")
        (runtime_path / "dataset_statistics.json").write_bytes(
            (source_runtime / "dataset_statistics.json").read_bytes()
        )
        ttt_config = OmegaConf.load(
            project / "configs/metattt_adaptation.example.yaml"
        )
        ttt_config.metattt.adaptation.max_steps = 6

        from starVLA.model.framework.VLA_JEPA import VLA_JEPA  # noqa: F401
        from starVLA.model.framework.base_framework import baseframework

        start = time.monotonic()
        model = baseframework.from_pretrained(str(checkpoint))
        model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        torch.npu.synchronize()
        report["model_load_seconds"] = time.monotonic() - start
        base_runtime = build_vla_jepa_ttt_runtime(model, ttt_config)
        adapters = base_runtime.adapters
        baseline_state = adapters.adapter_state_dict()
        trainable = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

        validation_batch = _batch_for(
            spec.manifest, [selected_heldout], decoder, validation_group
        )
        images = [
            Image.fromarray(
                validation_batch.video[0, view, 4].permute(1, 2, 0).numpy()
            ).resize((224, 224))
            for view in range(2)
        ]
        probe_state = np.zeros(
            (1, 1, int(checkpoint_config.framework.action_model.state_dim)),
            dtype=np.float32,
        )

        for condition, selections in conditions.items():
            adapters.load_adapter_state_dict(baseline_state)
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.npu.manual_seed_all(args.seed)
            train_batch = _batch_for(
                train_manifest, selections, decoder, group
            )

            def action():
                random.seed(args.seed)
                np.random.seed(args.seed)
                torch.manual_seed(args.seed)
                torch.npu.manual_seed_all(args.seed)
                with torch.inference_mode():
                    prediction = model.predict_action(
                        batch_images=[images],
                        instructions=[validation_batch.lang[0]],
                        state=probe_state,
                    )
                return torch.as_tensor(
                    np.asarray(prediction["normalized_actions"], dtype=np.float32)
                ).clone()

            action_before = action()
            optimizer_config = TTTOptimizerConfig(
                learning_rate=1e-5,
                max_steps=6,
                max_grad_norm=float(ttt_config.metattt.adaptation.max_grad_norm),
                weight_decay=float(ttt_config.metattt.adaptation.weight_decay),
                drift_weight=float(ttt_config.metattt.adaptation.drift_weight),
            )
            optimizer = build_ttt_optimizer(adapters, optimizer_config)
            state = AdapterStateManager(adapters, optimizer)
            engine = PhaseTTTAdapter(adapters, optimizer, state, optimizer_config)
            runtime = VLAJEPATTTRuntime(
                adapters=adapters,
                optimizer=optimizer,
                state=state,
                engine=engine,
                optimizer_config=optimizer_config,
                validation_config=ValidationConfig(
                    min_phase_improvement=0.0,
                    max_nonphase_degradation=0.02,
                    max_action_drift=0.10,
                    score_threshold=None,
                    nonphase_penalty=1.0,
                    action_penalty=1.0,
                ),
                phase_split_config=PhaseSplitConfig(
                    validation_fraction=0.25,
                    strategy="uniform",
                    min_train_positions=1,
                    min_validation_positions=1,
                ),
            )
            start = time.monotonic()
            result = adapt_vla_jepa_condition_batches(
                runtime,
                model,
                train_batch,
                validation_batch,
                episode_id=f"task-match-{condition}",
                action_closure=action,
            )
            torch.npu.synchronize()
            action_after = action()
            transaction = asdict(result.transaction)
            _validate_transaction(transaction, expected_steps=6)
            report["conditions"][condition] = {
                "train_video_ids": train_batch.video_id,
                "train_total_token_mass": float(
                    train_batch.phase_token_mask.sum().cpu()
                ),
                "baseline_phase_loss": result.baseline_phase_loss,
                "baseline_nonphase_loss": result.baseline_nonphase_loss,
                "transaction": transaction,
                "action_effect": _action_metrics(action_before, action_after),
                "adapt_seconds": time.monotonic() - start,
            }
            adapters.load_adapter_state_dict(baseline_state)
            save()

        matched = report["conditions"]["matched"]["transaction"]["validation"]
        mismatched = report["conditions"]["mismatched"]["transaction"]["validation"]
        fixed = report["conditions"]["fixed_prefix"]["transaction"]["validation"]
        report["paired_result"] = {
            "matched_phase_improvement": matched["phase_improvement"],
            "mismatched_phase_improvement": mismatched["phase_improvement"],
            "fixed_prefix_phase_improvement": fixed["phase_improvement"],
            "matched_minus_mismatched": (
                matched["phase_improvement"] - mismatched["phase_improvement"]
            ),
            "matched_minus_fixed_prefix": (
                matched["phase_improvement"] - fixed["phase_improvement"]
            ),
        }
        report["status"] = "COMPLETE"
        save()
    except BaseException as error:
        report.update({"status": "FAILED", "error": repr(error)})
        save()
        raise


if __name__ == "__main__":
    main()
