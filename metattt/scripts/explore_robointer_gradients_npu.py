"""Diagnose whether RoboInter source pools produce distinct TTT gradients.

This script performs no parameter update. It compares LoRA gradients induced
by related, harmful, irrelevant, and related-subsample contact batches against
the held-out feature-loss gradient. It is a root-cause probe after the full
selection matrix returned a no-go.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

from metattt.scripts.sweep_robointer_npu import (
    GroupSpec,
    _cpu_tensor,
    _expanded_manifest,
    _window_config,
)


def _cosine(left, right):
    import torch

    denominator = left.norm() * right.norm()
    if float(denominator) == 0:
        return None
    return float(torch.dot(left, right) / denominator)


def _orthogonalize(source, directions):
    import torch

    residual = source.clone()
    for direction in directions:
        norm = direction.norm()
        if float(norm) == 0:
            continue
        unit = direction / norm
        residual = residual - torch.dot(residual, unit) * unit
    return residual


def _gradient_bundle(model, adapters, batch, phase_mask):
    import torch

    for parameter in adapters.adapter_parameters():
        parameter.grad = None
    output = model.forward(
        batch,
        phase_token_mask=phase_mask,
        retrieval_weight=batch.retrieval_weight,
    )
    loss = output["wm_loss"]
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
        raise RuntimeError("VLA-JEPA forward must return scalar wm_loss")
    loss.backward()
    gradients = []
    named_gradients = {}
    norm_square = 0.0
    for name, parameter in adapters.named_adapter_parameters():
        if parameter.grad is None:
            raise RuntimeError("LoRA parameter has no gradient")
        value = _cpu_tensor(parameter.grad).flatten()
        gradients.append(value)
        named_gradients[name] = value
        norm_square += float(value.square().sum())
    vector = torch.cat(gradients)
    return {
        "loss": float(loss.detach().to(device="cpu", dtype=torch.float32)),
        "gradient": vector,
        "named_gradients": named_gradients,
        "gradient_norm": math.sqrt(norm_square),
    }


def _batch_for(manifest, selections, decoder, group):
    from metattt.data import PhaseVideoCollator, PhaseVideoDataset

    dataset = PhaseVideoDataset(
        manifest, selections, decoder, _window_config(group)
    )
    batch = PhaseVideoCollator(tubelet_size=2)(
        [dataset[index] for index in range(len(dataset))]
    )
    return batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    report = {
        "status": "STARTED",
        "run_kind": "robointer_ttt_gradient_diagnostic",
        "simulator_rollout": False,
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
        from metattt.data import build_phase_bank_decoder, load_phase_selections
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
        group = GroupSpec("diagnostic-r2", 16, 6, 2, 3)
        manifest = _expanded_manifest(spec.manifest, group)
        decoder = build_phase_bank_decoder(
            spec.manifest,
            output_size=spec.decode_size,
            video_root=spec.video_root,
        )

        related = load_phase_selections(bank / "related_train_selections.json")
        harmful = load_phase_selections(bank / "harmful_selections.json")
        irrelevant = load_phase_selections(bank / "irrelevant_selections.json")
        heldout = load_phase_selections(bank / "related_heldout_selections.json")
        selections = {
            "related_first16": related[:16],
            "related_last16": related[-16:],
            "related_all40": related,
            "harmful_first16": harmful[:16],
            "irrelevant_first16": irrelevant[:16],
        }
        batches = {
            name: _batch_for(manifest, value, decoder, group)
            for name, value in selections.items()
        }
        validation_batch = _batch_for(manifest, heldout, decoder, group)

        weights = args.model_root / "weights"
        runtime_path = args.model_root / "runtime_npu"
        runtime_path.mkdir(parents=True, exist_ok=True)
        source_runtime = weights / "runtime/VLA-JEPA-LIBERO"
        ttt_config = OmegaConf.load(
            project / "configs/metattt_adaptation.example.yaml"
        )
        ttt_config.framework = OmegaConf.create(
            {
                "qwenvl": {
                    "base_vlm": str(weights / "Qwen3-VL-2B-Instruct"),
                    "attn_implementation": "eager",
                    "device_map": "cpu",
                },
                "vj2_model": {
                    "base_encoder": str(weights / "vjepa2-vitl-fpc64-256"),
                    "attn_implementation": "eager",
                },
            }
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
        (runtime_path / "dataset_statistics.json").write_bytes(
            (source_runtime / "dataset_statistics.json").read_bytes()
        )
        checkpoint_dir = runtime_path / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        checkpoint = checkpoint_dir / "VLA-JEPA-LIBERO.pt"
        source_checkpoint = weights / "VLA-JEPA/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt"
        if not checkpoint.exists():
            checkpoint.symlink_to(source_checkpoint)

        from starVLA.model.framework.VLA_JEPA import VLA_JEPA  # noqa: F401
        from starVLA.model.framework.base_framework import baseframework

        start = time.monotonic()
        model = baseframework.from_pretrained(str(checkpoint))
        model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        torch.npu.synchronize()
        report["model_load_seconds"] = time.monotonic() - start
        runtime = build_vla_jepa_ttt_runtime(model, ttt_config)
        adapters = runtime.adapters

        validation = _gradient_bundle(
            model, adapters, validation_batch, validation_batch.phase_token_mask
        )
        report["validation"] = {
            "loss": validation["loss"],
            "gradient_norm": validation["gradient_norm"],
        }
        conditions = {}
        for name, batch in batches.items():
            result = _gradient_bundle(
                model, adapters, batch, batch.phase_token_mask
            )
            conditions[name] = {
                "loss": result["loss"],
                "gradient_norm": result["gradient_norm"],
                "gradient": result["gradient"],
                "named_gradients": result["named_gradients"],
                "cosine_to_validation": _cosine(
                    result["gradient"], validation["gradient"]
                ),
            }
            for other_name, other in conditions.items():
                if other_name == name:
                    continue
                cosine = _cosine(other["gradient"], result["gradient"])
                other.setdefault("cosine_to_others", {})[name] = cosine
                conditions[name].setdefault("cosine_to_others", {})[
                    other_name
                ] = cosine
            report["conditions"] = {
                key: {
                    metric: value
                    for metric, value in condition.items()
                    if metric not in {"gradient", "named_gradients"}
                }
                for key, condition in conditions.items()
            }
            save()

        control_directions = [
            conditions["harmful_first16"]["gradient"],
            conditions["irrelevant_first16"]["gradient"],
        ]
        residual_analysis = {}
        for name in ("related_first16", "related_last16", "related_all40"):
            source = conditions[name]["gradient"]
            residual = _orthogonalize(source, control_directions)
            source_norm = float(source.norm())
            residual_norm = float(residual.norm())
            residual_analysis[name] = {
                "raw_cosine_to_validation": _cosine(
                    source, validation["gradient"]
                ),
                "control_projected_cosine_to_validation": _cosine(
                    residual, validation["gradient"]
                ),
                "residual_norm_ratio": (
                    residual_norm / source_norm if source_norm else None
                ),
                "residual_norm": residual_norm,
            }
        report["control_projected_residual_analysis"] = residual_analysis

        related_named = conditions["related_all40"]["named_gradients"]
        irrelevant_named = conditions["irrelevant_first16"]["named_gradients"]
        harmful_named = conditions["harmful_first16"]["named_gradients"]
        validation_named = validation["named_gradients"]
        layer_rows = []
        for name in related_named:
            related_irrelevant = _cosine(
                related_named[name], irrelevant_named[name]
            )
            related_harmful = _cosine(
                related_named[name], harmful_named[name]
            )
            validation_alignment = _cosine(
                related_named[name], validation_named[name]
            )
            layer_rows.append(
                {
                    "parameter": name,
                    "related_vs_irrelevant_cosine": related_irrelevant,
                    "related_vs_harmful_cosine": related_harmful,
                    "related_vs_validation_cosine": validation_alignment,
                    "source_discrimination": (
                        None
                        if related_irrelevant is None
                        else 1.0 - related_irrelevant
                    ),
                }
            )
        layer_rows.sort(
            key=lambda row: (
                row["source_discrimination"] is None,
                -(row["source_discrimination"] or 0.0),
            )
        )
        report["layer_gradient_diagnostics"] = {
            "count": len(layer_rows),
            "related_vs_irrelevant_cosine_below_0_8": sum(
                row["related_vs_irrelevant_cosine"] is not None
                and row["related_vs_irrelevant_cosine"] < 0.8
                for row in layer_rows
            ),
            "related_vs_irrelevant_cosine_below_0_5": sum(
                row["related_vs_irrelevant_cosine"] is not None
                and row["related_vs_irrelevant_cosine"] < 0.5
                for row in layer_rows
            ),
            "most_distinct_layers": layer_rows[:10],
        }
        save()

        report["status"] = "COMPLETE"
        save()
    except BaseException as error:
        report.update({"status": "FAILED", "error": repr(error)})
        save()
        raise


if __name__ == "__main__":
    main()
