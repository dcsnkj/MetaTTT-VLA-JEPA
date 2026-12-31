"""Strict real-checkpoint and LoRA-runtime load preflight for M5."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--expected-project-revision", required=True)
    parser.add_argument("--action-stats-key", default="franka")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite model-load preflight: {args.output}")

    project_root = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != args.expected_project_revision:
        raise RuntimeError("preflight worktree revision differs from expectation")
    if subprocess.check_output(
        ["git", "-C", str(project_root), "status", "--short"], text=True
    ).strip():
        raise RuntimeError("preflight worktree must be clean")

    checkpoint = args.checkpoint.expanduser().absolute()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    checkpoint_realpath = checkpoint.resolve(strict=True)
    checkpoint_config = checkpoint.parent.parent / "config.yaml"
    runtime_config = args.runtime_config.resolve(strict=True)
    if not checkpoint_config.is_file():
        raise FileNotFoundError(checkpoint_config)

    import torch
    from omegaconf import OmegaConf

    from metattt.adaptation import build_vla_jepa_ttt_runtime
    from starVLA.model.framework.base_framework import baseframework

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("M5 model-load preflight requires a real C500 device")
    torch.cuda.set_device(device)
    started = time.perf_counter()
    model = baseframework.from_pretrained(str(checkpoint))
    model = model.to(torch.bfloat16).to(device).eval()
    model.requires_grad_(False)
    load_seconds = time.perf_counter() - started
    try:
        action_statistics = model.norm_stats[args.action_stats_key]["action"]
    except KeyError as error:
        raise KeyError(
            f"checkpoint lacks action statistics {args.action_stats_key!r}"
        ) from error
    runtime = build_vla_jepa_ttt_runtime(model, OmegaConf.load(runtime_config))
    trainable = sum(
        parameter.numel() for parameter in runtime.adapters.adapter_parameters()
    )
    if trainable <= 0:
        raise RuntimeError("adaptation runtime exposed no trainable adapters")

    report = {
        "schema_version": 1,
        "run_kind": "real_checkpoint_m5_model_load_preflight",
        "validation_passed": True,
        "project_revision": revision,
        "checkpoint": {
            "path": str(checkpoint),
            "realpath": str(checkpoint_realpath),
            "bytes": checkpoint_realpath.stat().st_size,
            "config_path": str(checkpoint_config.resolve(strict=True)),
            "config_sha256": sha256_file(checkpoint_config),
        },
        "runtime_config": {
            "path": str(runtime_config),
            "sha256": sha256_file(runtime_config),
        },
        "model": {
            "class": type(model).__name__,
            "dtype": "bfloat16",
            "device": str(device),
            "model_load_seconds": load_seconds,
            "action_stats_key": args.action_stats_key,
            "action_min_count": len(action_statistics["min"]),
            "action_max_count": len(action_statistics["max"]),
            "future_action_window_size": int(model.future_action_window_size),
            "trainable_adapter_parameter_count": trainable,
        },
        "claim_boundary": "This proves strict offline model and M5 adaptation-runtime loading only; it is not a rollout outcome.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
