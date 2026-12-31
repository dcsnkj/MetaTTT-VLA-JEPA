from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from metattt.evaluation.libero_config import prepare_libero_config


def _libero_source(tmp_path: Path) -> Path:
    source = tmp_path / "LIBERO"
    package = source / "libero" / "libero"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    for name in ("bddl_files", "init_files", "assets"):
        (package / name).mkdir()
    return source


def test_prepare_libero_config_is_complete_and_reusable(tmp_path: Path) -> None:
    source = _libero_source(tmp_path)
    config_root = tmp_path / "runtime" / "worker-0"
    dataset_root = tmp_path / "runtime" / "datasets"

    first = prepare_libero_config(
        dependency_roots=[source],
        config_root=config_root,
        dataset_root=dataset_root,
    )
    second = prepare_libero_config(
        dependency_roots=[source],
        config_root=config_root,
        dataset_root=dataset_root,
    )

    assert first == second == config_root / "config.yaml"
    payload = json.loads(first.read_text(encoding="utf-8"))
    assert payload["benchmark_root"] == str(source / "libero" / "libero")
    assert payload["datasets"] == str(dataset_root)
    assert dataset_root.is_dir()


def test_prepare_libero_config_is_safe_under_concurrency(tmp_path: Path) -> None:
    source = _libero_source(tmp_path)
    config_root = tmp_path / "runtime" / "shared"
    dataset_root = tmp_path / "runtime" / "datasets"

    def prepare(_: int) -> Path:
        return prepare_libero_config(
            dependency_roots=[source],
            config_root=config_root,
            dataset_root=dataset_root,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        paths = list(executor.map(prepare, range(32)))

    assert set(paths) == {config_root / "config.yaml"}
    assert json.loads(paths[0].read_text(encoding="utf-8"))["datasets"] == str(dataset_root)


def test_prepare_libero_config_rejects_path_drift(tmp_path: Path) -> None:
    source = _libero_source(tmp_path)
    config_root = tmp_path / "runtime" / "worker-0"
    config_root.mkdir(parents=True)
    (config_root / "config.yaml").write_text("{}\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="does not match frozen paths"):
        prepare_libero_config(
            dependency_roots=[source],
            config_root=config_root,
            dataset_root=tmp_path / "datasets",
        )


def test_prepare_libero_config_requires_unique_source(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="exactly one LIBERO package root"):
        prepare_libero_config(
            dependency_roots=[tmp_path],
            config_root=tmp_path / "config",
            dataset_root=tmp_path / "datasets",
        )
