"""Fail-closed readiness checks for a real RoboCasa runtime."""

from __future__ import annotations

import importlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RoboCasaPreflightResult:
    ready: bool
    robocasa_root: str
    robosuite_version: str | None
    checks: dict[str, bool]
    blockers: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _has_payload(directory: Path) -> bool:
    return directory.is_dir() and any(path.is_file() for path in directory.rglob("*"))


def check_robocasa_runtime(robocasa_root: str | Path) -> RoboCasaPreflightResult:
    """Audit runtime prerequisites without importing RoboCasa or creating an env."""

    root = Path(robocasa_root).expanduser().resolve()
    package = root / "robocasa"
    assets = package / "models" / "assets"
    checks = {
        "source_tree": (root / "setup.py").is_file() and (package / "__init__.py").is_file(),
        "fixture_assets": _has_payload(assets / "fixtures"),
        "scene_assets": _has_payload(assets / "scenes"),
        "object_assets": _has_payload(assets / "objects"),
        "texture_assets": _has_payload(assets / "textures"),
        "robosuite_import": False,
        "panda_omron_available": False,
    }
    blockers: list[str] = []
    robosuite_version: str | None = None

    try:
        robosuite = importlib.import_module("robosuite")
        checks["robosuite_import"] = True
        robosuite_version = str(getattr(robosuite, "__version__", "unknown"))
        robots = importlib.import_module("robosuite.models.robots")
        checks["panda_omron_available"] = hasattr(robots, "PandaOmron")
    except (ImportError, AttributeError) as exc:
        blockers.append(f"robosuite import failed: {exc}")

    labels = {
        "source_tree": "RoboCasa source tree is incomplete",
        "fixture_assets": "fixture assets are missing",
        "scene_assets": "scene assets are missing",
        "object_assets": "object assets are missing",
        "texture_assets": "texture assets are missing",
        "robosuite_import": "robosuite is not importable",
        "panda_omron_available": "robosuite does not provide PandaOmron",
    }
    for name, passed in checks.items():
        if not passed and not (name == "robosuite_import" and blockers):
            blockers.append(labels[name])

    return RoboCasaPreflightResult(
        ready=all(checks.values()),
        robocasa_root=str(root),
        robosuite_version=robosuite_version,
        checks=checks,
        blockers=tuple(blockers),
    )
