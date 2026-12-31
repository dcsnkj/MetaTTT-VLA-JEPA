from __future__ import annotations

from metattt.evaluation.deepspeed_preflight import (
    DeepSpeedRuntimeFacts,
    evaluate_deepspeed_runtime,
)


def _facts(tmp_path, *, gpu_count: int = 2, launcher: str | None = "/bin/accelerate"):
    cuda_home = tmp_path / "cuda"
    (cuda_home / "bin").mkdir(parents=True)
    nvcc = cuda_home / "bin" / "nvcc"
    nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    return DeepSpeedRuntimeFacts(
        python_executable="/env/bin/python",
        torch_version="2.6-test",
        accelerate_version="1.5-test",
        deepspeed_version="0.16-test",
        accelerate_launcher=launcher,
        cuda_home=str(cuda_home),
        cuda_available=True,
        available_gpu_count=gpu_count,
        nvcc_probe_ok=True,
        nvcc_probe_output="release 11.6",
    )


def test_preflight_accepts_complete_two_gpu_runtime(tmp_path) -> None:
    result = evaluate_deepspeed_runtime(_facts(tmp_path))
    assert result.ready is True
    assert result.blockers == ()
    assert result.warnings == ()


def test_preflight_reports_missing_nvcc_and_metax_cucc(tmp_path) -> None:
    facts = _facts(tmp_path)
    cuda_home = tmp_path / "cuda"
    (cuda_home / "bin" / "nvcc").unlink()
    (cuda_home / "bin" / "cucc").write_text("bridge", encoding="utf-8")
    facts = DeepSpeedRuntimeFacts(
        **{
            **facts.__dict__,
            "nvcc_probe_ok": False,
            "nvcc_probe_output": None,
        }
    )
    result = evaluate_deepspeed_runtime(facts)
    assert result.ready is False
    assert result.blockers == ("CUDA_HOME/bin/nvcc is missing",)
    assert any("bin/cucc" in warning for warning in result.warnings)


def test_preflight_reports_gpu_shortage_and_module_launcher_fallback(tmp_path) -> None:
    result = evaluate_deepspeed_runtime(
        _facts(tmp_path, gpu_count=1, launcher=None), required_gpu_count=2
    )
    assert result.ready is False
    assert "fewer than 2 CUDA-compatible GPUs are visible" in result.blockers
    assert any("accelerate.commands.launch" in warning for warning in result.warnings)


def test_preflight_rejects_non_positive_gpu_requirement(tmp_path) -> None:
    try:
        evaluate_deepspeed_runtime(_facts(tmp_path), required_gpu_count=0)
    except ValueError as exc:
        assert str(exc) == "required_gpu_count must be positive"
    else:
        raise AssertionError("expected required_gpu_count validation")
