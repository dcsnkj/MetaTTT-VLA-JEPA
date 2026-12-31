"""Fail-closed readiness checks for a real multi-GPU DeepSpeed TTT launch."""

from __future__ import annotations

import importlib.metadata
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DeepSpeedRuntimeFacts:
    python_executable: str
    torch_version: str | None
    accelerate_version: str | None
    deepspeed_version: str | None
    accelerate_launcher: str | None
    cuda_home: str | None
    cuda_available: bool
    available_gpu_count: int
    nvcc_probe_ok: bool
    nvcc_probe_output: str | None


@dataclass(frozen=True)
class DeepSpeedPreflightResult:
    ready: bool
    required_gpu_count: int
    facts: DeepSpeedRuntimeFacts
    checks: dict[str, bool]
    blockers: tuple[str, ...]
    warnings: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_deepspeed_runtime_facts(
    *, compiler_timeout_seconds: float = 10.0
) -> DeepSpeedRuntimeFacts:
    """Collect facts without importing DeepSpeed or creating a distributed engine.

    Importing DeepSpeed itself calls ``CUDA_HOME/bin/nvcc -V`` in the currently
    installed release, so the compiler is probed first and reported as a normal
    readiness failure instead of allowing an opaque launcher crash.
    """

    if compiler_timeout_seconds <= 0:
        raise ValueError("compiler_timeout_seconds must be positive")

    torch_version: str | None = None
    cuda_home: str | None = None
    cuda_available = False
    available_gpu_count = 0
    try:
        import torch
        from torch.utils.cpp_extension import CUDA_HOME

        torch_version = str(torch.__version__)
        cuda_home = None if CUDA_HOME is None else str(Path(CUDA_HOME).resolve())
        cuda_available = bool(torch.cuda.is_available())
        available_gpu_count = int(torch.cuda.device_count())
    except (ImportError, OSError, RuntimeError):
        pass

    nvcc_probe_ok = False
    nvcc_probe_output: str | None = None
    if cuda_home is not None:
        nvcc = Path(cuda_home) / "bin" / "nvcc"
        if nvcc.is_file() and nvcc.stat().st_mode & 0o111:
            try:
                completed = subprocess.run(
                    [str(nvcc), "-V"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=compiler_timeout_seconds,
                )
                nvcc_probe_output = (completed.stdout + completed.stderr).strip()
                nvcc_probe_ok = completed.returncode == 0
            except (OSError, subprocess.TimeoutExpired) as exc:
                nvcc_probe_output = str(exc)

    return DeepSpeedRuntimeFacts(
        python_executable=sys.executable,
        torch_version=torch_version,
        accelerate_version=_package_version("accelerate"),
        deepspeed_version=_package_version("deepspeed"),
        accelerate_launcher=shutil.which("accelerate"),
        cuda_home=cuda_home,
        cuda_available=cuda_available,
        available_gpu_count=available_gpu_count,
        nvcc_probe_ok=nvcc_probe_ok,
        nvcc_probe_output=nvcc_probe_output,
    )


def evaluate_deepspeed_runtime(
    facts: DeepSpeedRuntimeFacts, *, required_gpu_count: int = 2
) -> DeepSpeedPreflightResult:
    """Evaluate collected facts using the minimum two-GPU ZeRO-2 contract."""

    if required_gpu_count < 1:
        raise ValueError("required_gpu_count must be positive")

    cuda_home = None if facts.cuda_home is None else Path(facts.cuda_home)
    nvcc = None if cuda_home is None else cuda_home / "bin" / "nvcc"
    cucc = None if cuda_home is None else cuda_home / "bin" / "cucc"
    checks = {
        "torch_installed": facts.torch_version is not None,
        "accelerate_installed": facts.accelerate_version is not None,
        "deepspeed_installed": facts.deepspeed_version is not None,
        "cuda_available": facts.cuda_available,
        "gpu_count": facts.available_gpu_count >= required_gpu_count,
        "cuda_home": cuda_home is not None,
        "nvcc_executable": bool(nvcc is not None and nvcc.is_file()),
        "nvcc_probe": facts.nvcc_probe_ok,
    }
    labels = {
        "torch_installed": "PyTorch is not importable",
        "accelerate_installed": "Accelerate is not installed",
        "deepspeed_installed": "DeepSpeed is not installed",
        "cuda_available": "torch.cuda is not available",
        "gpu_count": (
            f"fewer than {required_gpu_count} CUDA-compatible GPUs are visible"
        ),
        "cuda_home": "torch.utils.cpp_extension.CUDA_HOME is unset",
        "nvcc_executable": "CUDA_HOME/bin/nvcc is missing",
        "nvcc_probe": "CUDA_HOME/bin/nvcc -V did not complete successfully",
    }
    blockers = tuple(
        labels[name]
        for name, passed in checks.items()
        if not passed and not (name == "nvcc_probe" and not checks["nvcc_executable"])
    )
    warnings: list[str] = []
    if facts.accelerate_version is not None and facts.accelerate_launcher is None:
        warnings.append(
            "the accelerate console script is absent; use "
            "python -m accelerate.commands.launch"
        )
    if (
        not checks["nvcc_executable"]
        and cucc is not None
        and cucc.is_file()
    ):
        warnings.append(
            "the MetaX CUDA bridge provides bin/cucc but this DeepSpeed release "
            "requires bin/nvcc during import"
        )

    return DeepSpeedPreflightResult(
        ready=all(checks.values()),
        required_gpu_count=required_gpu_count,
        facts=facts,
        checks=checks,
        blockers=blockers,
        warnings=tuple(warnings),
    )


def check_deepspeed_runtime(
    *, required_gpu_count: int = 2, compiler_timeout_seconds: float = 10.0
) -> DeepSpeedPreflightResult:
    facts = collect_deepspeed_runtime_facts(
        compiler_timeout_seconds=compiler_timeout_seconds
    )
    return evaluate_deepspeed_runtime(facts, required_gpu_count=required_gpu_count)
