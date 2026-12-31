"""Non-interactive, race-safe LIBERO configuration for real evaluations."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Iterable


def _find_libero_package_root(dependency_roots: Iterable[Path]) -> Path:
    candidates: list[Path] = []
    for dependency_root in dependency_roots:
        package_root = dependency_root.resolve() / "libero" / "libero"
        if (package_root / "__init__.py").is_file():
            candidates.append(package_root)
    if len(candidates) != 1:
        raise RuntimeError(
            "expected exactly one LIBERO package root in --libero-python-path, "
            f"found {len(candidates)}"
        )
    return candidates[0]


def prepare_libero_config(
    *,
    dependency_roots: Iterable[Path],
    config_root: Path,
    dataset_root: Path,
) -> Path:
    """Create a deterministic config before importing LIBERO.

    LIBERO's import-time setup uses a check-then-mkdir sequence followed by an
    interactive prompt. Preparing the complete file atomically prevents both
    the concurrent mkdir race and background workers waiting for stdin.
    """

    package_root = _find_libero_package_root(dependency_roots)
    paths = {
        "benchmark_root": package_root,
        "bddl_files": package_root / "bddl_files",
        "init_states": package_root / "init_files",
        "datasets": dataset_root.resolve(),
        "assets": package_root / "assets",
    }
    missing = [str(path) for key, path in paths.items() if key != "datasets" and not path.exists()]
    if missing:
        raise FileNotFoundError(f"incomplete LIBERO source tree: {missing}")

    config_root = config_root.resolve()
    config_root.mkdir(parents=True, exist_ok=True)
    paths["datasets"].mkdir(parents=True, exist_ok=True)
    payload = {key: str(path) for key, path in paths.items()}
    config_file = config_root / "config.yaml"

    if config_file.exists():
        try:
            current = json.loads(config_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid existing LIBERO config: {config_file}") from exc
        if current != payload:
            raise RuntimeError(f"existing LIBERO config does not match frozen paths: {config_file}")
        return config_file

    descriptor, temporary_name = tempfile.mkstemp(
        dir=config_root,
        prefix="config.",
        suffix=".tmp",
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, config_file)
    finally:
        temporary.unlink(missing_ok=True)

    if json.loads(config_file.read_text(encoding="utf-8")) != payload:
        raise RuntimeError(f"LIBERO config verification failed: {config_file}")
    return config_file
