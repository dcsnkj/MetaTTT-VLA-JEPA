"""Test whether instruction-matched videos have held-out-specific gradients.

No optimizer step is performed. For each related held-out video, this script
compares the LoRA gradient of same-instruction training videos, a same-count
cross-instruction control, and the current fixed-prefix selection convention.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

from metattt.scripts.explore_robointer_gradients_npu import (
    _batch_for,
    _cosine,
    _gradient_bundle,
)
from metattt.scripts.sweep_robointer_npu import GroupSpec, _expanded_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    report = {
        "status": "STARTED",
        "run_kind": "robointer_task_matching_gradient_diagnostic",
        "parameter_update_performed": False,
        "seed": args.seed,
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
        from omegaconf import OmegaConf

        from metattt.adaptation import build_vla_jepa_ttt_runtime
        from metattt.data import (
            PhaseSelection,
            build_phase_bank_decoder,
            load_phase_selections,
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
        group = GroupSpec("task-matching-r2", 16, 6, 2, 3)
        manifest = _expanded_manifest(spec.manifest, group)
        decoder = build_phase_bank_decoder(
            spec.manifest,
            output_size=spec.decode_size,
            video_root=spec.video_root,
        )
        train = load_phase_selections(bank / "related_train_selections.json")
        heldout = load_phase_selections(bank / "related_heldout_selections.json")
        instruction_by_video = {
            video.video_id: video.instruction for video in spec.manifest
        }
        train_by_instruction: dict[str, list[PhaseSelection]] = {}
        for selection in train:
            train_by_instruction.setdefault(
                instruction_by_video[selection.video_id], []
            ).append(selection)
        all_instructions = sorted(train_by_instruction)

        weights = args.model_root / "weights"
        runtime_path = args.model_root / "runtime_npu"
        runtime_path.mkdir(parents=True, exist_ok=True)
        source_runtime = weights / "runtime/VLA-JEPA-LIBERO"
        source_checkpoint = weights / "VLA-JEPA/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt"
        checkpoint = runtime_path / "checkpoints/VLA-JEPA-LIBERO.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if not checkpoint.exists():
            checkpoint.symlink_to(source_checkpoint)
        (runtime_path / "dataset_statistics.json").write_bytes(
            (source_runtime / "dataset_statistics.json").read_bytes()
        )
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
        runtime = build_vla_jepa_ttt_runtime(model, ttt_config)
        adapters = runtime.adapters

        rows = []
        for index, heldout_selection in enumerate(heldout):
            instruction = instruction_by_video[heldout_selection.video_id]
            matched = list(train_by_instruction[instruction])
            count = min(7, len(matched))
            matched = matched[:count]
            other = [
                selection
                for selection in train
                if instruction_by_video[selection.video_id] != instruction
            ]
            mismatched = random.Random(args.seed * 1000 + index).sample(
                other, count
            )
            fixed_prefix = train[:count]

            def gradients_for(selections):
                batch = _batch_for(manifest, selections, decoder, group)
                return _gradient_bundle(
                    model, adapters, batch, batch.phase_token_mask
                )

            validation = gradients_for([heldout_selection])
            matched_result = gradients_for(matched)
            mismatched_result = gradients_for(mismatched)
            prefix_result = gradients_for(fixed_prefix)
            row = {
                "heldout_video_id": heldout_selection.video_id,
                "instruction": instruction,
                "train_count": count,
                "matched_video_ids": [item.video_id for item in matched],
                "mismatched_video_ids": [item.video_id for item in mismatched],
                "fixed_prefix_video_ids": [item.video_id for item in fixed_prefix],
                "validation_loss": validation["loss"],
                "matched_cosine_to_validation": _cosine(
                    matched_result["gradient"], validation["gradient"]
                ),
                "mismatched_cosine_to_validation": _cosine(
                    mismatched_result["gradient"], validation["gradient"]
                ),
                "fixed_prefix_cosine_to_validation": _cosine(
                    prefix_result["gradient"], validation["gradient"]
                ),
                "matched_vs_mismatched_cosine": _cosine(
                    matched_result["gradient"], mismatched_result["gradient"]
                ),
                "matched_gradient_norm": matched_result["gradient_norm"],
                "mismatched_gradient_norm": mismatched_result["gradient_norm"],
            }
            row["matched_minus_mismatched_alignment"] = (
                row["matched_cosine_to_validation"]
                - row["mismatched_cosine_to_validation"]
            )
            rows.append(row)
            report["rows"] = rows
            save()

        matched_values = [
            row["matched_minus_mismatched_alignment"] for row in rows
        ]
        report["summary"] = {
            "heldout_videos": len(rows),
            "matched_wins": sum(value > 0 for value in matched_values),
            "mean_matched_minus_mismatched_alignment": (
                sum(matched_values) / len(matched_values)
            ),
            "min_matched_minus_mismatched_alignment": min(matched_values),
            "max_matched_minus_mismatched_alignment": max(matched_values),
            "mean_matched_cosine_to_validation": (
                sum(row["matched_cosine_to_validation"] for row in rows)
                / len(rows)
            ),
            "mean_mismatched_cosine_to_validation": (
                sum(row["mismatched_cosine_to_validation"] for row in rows)
                / len(rows)
            ),
            "mean_fixed_prefix_cosine_to_validation": (
                sum(row["fixed_prefix_cosine_to_validation"] for row in rows)
                / len(rows)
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
