from __future__ import annotations

import sys
from types import ModuleType

from metattt.evaluation.robocasa_preflight import check_robocasa_runtime


def _source_tree(tmp_path, *, complete_assets: bool):
    root = tmp_path / "robocasa"
    package = root / "robocasa"
    (package / "models" / "assets").mkdir(parents=True)
    (root / "setup.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    for name in ("fixtures", "scenes", "objects", "textures"):
        directory = package / "models" / "assets" / name
        directory.mkdir()
        if complete_assets or name in {"fixtures", "scenes"}:
            (directory / "payload.txt").write_text("present", encoding="utf-8")
    return root


def _fake_robosuite(monkeypatch, *, panda_omron: bool) -> None:
    suite = ModuleType("robosuite")
    suite.__version__ = "1.5-test"
    models = ModuleType("robosuite.models")
    robots = ModuleType("robosuite.models.robots")
    if panda_omron:
        robots.PandaOmron = object
    monkeypatch.setitem(sys.modules, "robosuite", suite)
    monkeypatch.setitem(sys.modules, "robosuite.models", models)
    monkeypatch.setitem(sys.modules, "robosuite.models.robots", robots)


def test_preflight_accepts_compatible_runtime(tmp_path, monkeypatch) -> None:
    _fake_robosuite(monkeypatch, panda_omron=True)
    result = check_robocasa_runtime(_source_tree(tmp_path, complete_assets=True))
    assert result.ready is True
    assert result.blockers == ()
    assert result.robosuite_version == "1.5-test"


def test_preflight_reports_missing_assets_and_robot(tmp_path, monkeypatch) -> None:
    _fake_robosuite(monkeypatch, panda_omron=False)
    result = check_robocasa_runtime(_source_tree(tmp_path, complete_assets=False))
    assert result.ready is False
    assert result.checks["fixture_assets"] is True
    assert result.checks["scene_assets"] is True
    assert result.checks["object_assets"] is False
    assert result.checks["texture_assets"] is False
    assert "object assets are missing" in result.blockers
    assert "texture assets are missing" in result.blockers
    assert "robosuite does not provide PandaOmron" in result.blockers
