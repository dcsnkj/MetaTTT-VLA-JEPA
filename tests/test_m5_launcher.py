from pathlib import Path

import pytest

from metattt.scripts.run_m5_registered_study import (
    logical_checkpoint_path,
    selected_gpu_ids,
)


def test_m5_launcher_preserves_runtime_checkpoint_symlink(tmp_path: Path) -> None:
    released = tmp_path / "released" / "checkpoints" / "model.pt"
    released.parent.mkdir(parents=True)
    released.write_bytes(b"weights")
    runtime = tmp_path / "runtime" / "checkpoints" / "model.pt"
    runtime.parent.mkdir(parents=True)
    runtime.symlink_to(released)

    selected = logical_checkpoint_path(runtime)

    assert selected == runtime.absolute()
    assert selected != released.resolve()
    assert selected.resolve() == released.resolve()


def test_m5_launcher_accepts_explicit_noncontiguous_gpu_ids() -> None:
    assert selected_gpu_ids(3, "3,5,7") == (3, 5, 7)
    assert selected_gpu_ids(3, None) == (0, 1, 2)


@pytest.mark.parametrize("gpu_ids", ["3,3", "3,8", "3", "three,4"])
def test_m5_launcher_rejects_unsafe_gpu_id_lists(gpu_ids: str) -> None:
    with pytest.raises(ValueError):
        selected_gpu_ids(2, gpu_ids)
