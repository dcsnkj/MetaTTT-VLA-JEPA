"""Bounded real-weight RoboInter smoke on native Ascend NPU (no simulator).

This verifies model/gradient/transaction contracts, NOT LIBERO success rate.
The action probe uses real bank images and an explicitly synthetic zero state.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import hashlib
import math
from pathlib import Path
import random
import time
import traceback


def validate_smoke_transaction(transaction: dict, expected_steps: int) -> None:
    """Numerical abort/rollback is not a successful full-budget TTT smoke."""
    summary = transaction.get("step_summary") or {}
    steps = summary.get("steps") or []
    if len(steps) != expected_steps:
        raise RuntimeError("TTT did not complete the requested optimizer-step budget")
    for index, step in enumerate(steps, 1):
        if step.get("step") != index:
            raise RuntimeError("TTT step trace is not consecutive")
        for field in ("task_loss", "drift_loss", "total_loss", "gradient_norm"):
            value = step.get(field)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise RuntimeError(f"TTT trace contains non-finite or missing {field}")
        if step["gradient_norm"] < 0:
            raise RuntimeError("TTT gradient norm must not be negative")
    if not any(step["gradient_norm"] > 0 for step in steps):
        raise RuntimeError("TTT trace has no non-zero LoRA gradient")
    decision = transaction.get("validation")
    if not isinstance(decision, dict):
        raise RuntimeError("held-out/action validation was not performed")
    for field in ("phase_improvement", "nonphase_degradation", "action_drift", "score"):
        value = decision.get(field)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise RuntimeError(f"validation contains non-finite or missing {field}")
    committed, rolled_back = transaction.get("committed"), transaction.get("rolled_back")
    if not isinstance(committed, bool) or not isinstance(rolled_back, bool) or committed == rolled_back:
        raise RuntimeError("transaction must commit xor rollback")
    if decision.get("accepted") is not committed:
        raise RuntimeError("transaction outcome disagrees with validation")


def resolve_action_drift_limit(configured: float, override: float | None) -> float:
    """Allow a stricter engineering rollback probe, never relax the real gate."""
    if not math.isfinite(configured) or configured < 0:
        raise ValueError("configured action-drift limit must be finite and non-negative")
    if override is None:
        return configured
    if not math.isfinite(override) or not 0 <= override <= configured:
        raise ValueError("action-drift override must be finite, non-negative, and no looser than configured")
    return override


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder-only", action="store_true")
    parser.add_argument("--train-count", type=int, default=4)
    parser.add_argument("--heldout-count", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-action-drift", type=float, default=None,
                        help="optional stricter gate for an explicit rollback test")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "STARTED", "run_kind": "real_robointer_native_npu_smoke", "simulator_rollout": False}
    def save():
        (args.output / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    save()
    try:
        import numpy as np
        import torch
        import torch_npu
        from PIL import Image
        from omegaconf import OmegaConf
        from transformers import AutoModel, AutoVideoProcessor
        from metattt.data import PhaseVideoDataset, build_phase_bank_decoder
        from metattt.evaluation.phase_bank_runtime import resolve_phase_bank_runtime, load_fixed_source_split
        from metattt.adaptation import build_vla_jepa_ttt_runtime, adapt_vla_jepa_condition_batches

        project = Path(__file__).resolve().parents[2]
        device = torch.device("npu:0")
        torch.npu.set_device(device)
        assert torch.npu.is_available()
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        torch.npu.manual_seed_all(args.seed)
        spec = resolve_phase_bank_runtime(
            project_root=project, bank_dir=None,
            phase_video_config=project / "configs/robointer_contact_v1.yaml",
        )
        bank = spec.manifest_path.parent
        train_sel, val_sel = load_fixed_source_split(
            spec.manifest, bank / "related_train_selections.json", bank / "related_heldout_selections.json",
            train_count=args.train_count, validation_count=args.heldout_count,
        )
        decoder = build_phase_bank_decoder(spec.manifest, output_size=spec.decode_size, video_root=spec.video_root)
        collator = spec.build_collator(2)
        def batch(selections):
            dataset = PhaseVideoDataset(spec.manifest, selections, decoder, spec.window)
            return collator([dataset[i] for i in range(len(dataset))])
        train, validation = batch(train_sel), batch(val_sel)
        report.update({
            "torch": torch.__version__, "torch_npu": torch_npu.__version__,
            "device": str(device), "device_name": torch.npu.get_device_name(0),
            "train_video_ids": train.video_id, "heldout_video_ids": validation.video_id,
            "video_shape": list(train.video.shape), "mask": train.phase_token_mask.tolist(),
            "phase_bank": spec.as_report_dict(), "selection_mode": "fixed_order_engineering_smoke",
            "action_probe_state": "synthetic_zero_state_not_robot_telemetry",
            "attention_backend": "eager", "learning_rate": 1e-5, "steps": args.steps,
            "seed": args.seed, "seeded_model_and_adapter_initialization": True,
        })
        weights = args.model_root / "weights"
        if args.encoder_only:
            encoder = AutoModel.from_pretrained(weights / "vjepa2-vitl-fpc64-256", attn_implementation="eager")
            processor = AutoVideoProcessor.from_pretrained(weights / "vjepa2-vitl-fpc64-256")
            encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
            clips = train.video[:2].flatten(0, 1)
            pixels = torch.cat([processor(videos=clip, return_tensors="pt")["pixel_values_videos"] for clip in clips]).to(device)
            with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
                features = encoder.get_vision_features(pixel_values_videos=pixels)
            torch.npu.synchronize()
            assert torch.isfinite(features).all()
            assert train.phase_token_mask.shape[1] == train.video.shape[2] // encoder.config.tubelet_size - 1
            report.update({"status": "ENCODER_PASS", "features_shape": list(features.shape), "features_std": float(features.float().std()), "npu_peak_bytes": torch.npu.max_memory_allocated()})
            save()
            return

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
        (runtime_path / "dataset_statistics.json").write_bytes((source_runtime / "dataset_statistics.json").read_bytes())
        checkpoint = checkpoint_dir / "VLA-JEPA-LIBERO.pt"
        source_checkpoint = weights / "VLA-JEPA/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt"
        if not checkpoint.exists():
            checkpoint.symlink_to(source_checkpoint)
        assert checkpoint.resolve() == source_checkpoint.resolve()
        # Explicit import avoids relying on unrelated frameworks' optional dependencies.
        from starVLA.model.framework.VLA_JEPA import VLA_JEPA  # noqa: F401
        from starVLA.model.framework.base_framework import baseframework
        report["status"] = "LOADING_MODEL"
        report["source_sha256"] = {
            relative: hashlib.sha256((project / relative).read_bytes()).hexdigest()
            for relative in (
                "metattt/scripts/smoke_robointer_npu.py",
                "starVLA/model/framework/VLA_JEPA.py",
                "starVLA/model/modules/vlm/QWen3.py",
            )
        }
        save()
        start = time.monotonic()
        model = baseframework.from_pretrained(str(checkpoint))
        model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        torch.npu.synchronize()
        report["model_load_seconds"] = time.monotonic() - start
        report["parameter_count"] = sum(p.numel() for p in model.parameters())
        ttt_config = OmegaConf.load(project / "configs/metattt_adaptation.example.yaml")
        ttt_config.metattt.adaptation.max_steps = args.steps
        ttt_config.metattt.adaptation.learning_rate = 1e-5
        action_limit = resolve_action_drift_limit(
            float(ttt_config.metattt.validation.max_action_drift), args.max_action_drift
        )
        ttt_config.metattt.validation.max_action_drift = action_limit
        report["action_drift_limit"] = action_limit
        report["validation_protocol"] = (
            "configured_safety_gate" if args.max_action_drift is None
            else "explicit_stricter_action_drift_gate_probe"
        )
        runtime = build_vla_jepa_ttt_runtime(model, ttt_config)
        trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
        assert trainable and all(n.startswith("qwen_vl_interface.") for n in trainable)
        adapter_before = {n: p.detach().cpu().clone() for n, p in trainable.items()}
        report["trainable_names"] = list(trainable)
        report["trainable_parameters"] = sum(p.numel() for p in trainable.values())
        # CPU snapshots do not consume training HBM; verify every frozen tensor.
        frozen = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if not p.requires_grad}
        images = [Image.fromarray(train.video[0, view, 4].permute(1, 2, 0).numpy()).resize((224, 224)) for view in range(2)]
        state = np.zeros((1, 1, int(config.framework.action_model.state_dim)), dtype=np.float32)
        action_samples = []
        def action():
            random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
            torch.npu.manual_seed_all(args.seed)
            with torch.inference_mode():
                prediction = model.predict_action(batch_images=[images], instructions=[train.lang[0]], state=state)
            result = torch.as_tensor(np.asarray(prediction["normalized_actions"], dtype=np.float32)).clone()
            assert torch.isfinite(result).all()
            action_samples.append(result)
            return result
        action_before = action()
        report["status"] = "ADAPTING"
        save()
        start = time.monotonic()
        result = adapt_vla_jepa_condition_batches(
            runtime, model, train, validation, episode_id="robottt-robointer-real-npu",
            action_closure=action,
        )
        torch.npu.synchronize()
        report["adapt_seconds"] = time.monotonic() - start
        action_after = action()
        changed_frozen = [n for n, p in model.named_parameters() if n in frozen and not torch.equal(p.detach().cpu(), frozen[n])]
        assert not changed_frozen, changed_frozen[:10]
        transaction = asdict(result.transaction)
        report["transaction"] = transaction
        save()
        validate_smoke_transaction(transaction, args.steps)
        adapter_delta = max(
            float((p.detach().cpu().float() - adapter_before[n].float()).abs().max())
            for n, p in trainable.items()
        )
        if result.transaction.rolled_back and adapter_delta != 0:
            raise RuntimeError("rollback did not exactly restore the adapter parameters")
        if result.transaction.committed and adapter_delta == 0:
            raise RuntimeError("commit did not change any adapter parameter")
        report["max_adapter_change_after_transaction"] = adapter_delta
        report.update({
            "transaction": asdict(result.transaction),
            "baseline_phase_loss": result.baseline_phase_loss,
            "baseline_nonphase_loss": result.baseline_nonphase_loss,
            "frozen_parameters_changed": changed_frozen,
            "max_action_change_during_transaction": max(float((a-action_before).abs().max()) for a in action_samples),
            "max_action_change_after_transaction": float((action_after-action_before).abs().max()),
            "npu_peak_bytes": torch.npu.max_memory_allocated(),
            "status": "TRANSACTION_PASS",
        })
        report["action_sensitivity_demonstrated"] = report["max_action_change_during_transaction"] > 0
        torch.save({"adapter_parameters": {n:p.detach().cpu() for n,p in trainable.items()}, "committed":result.transaction.committed}, args.output / "adapter_state.pt")
        save()
        if not report["action_sensitivity_demonstrated"]:
            raise RuntimeError("TTT completed but no change in action output was demonstrated")
        print(json.dumps({k:report[k] for k in ("status","action_sensitivity_demonstrated","adapt_seconds","npu_peak_bytes")}), flush=True)
    except BaseException as error:
        report.update({"status": "FAILED", "error": repr(error), "traceback": traceback.format_exc()})
        save()
        raise


if __name__ == "__main__":
    main()
