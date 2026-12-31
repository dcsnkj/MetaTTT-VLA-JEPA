from __future__ import annotations

import subprocess
import sys

import pytest

from metattt.evaluation.robocasa_smoke import (
    minimal_drawer_scene,
    mujoco_geom_half_size,
    pad_arm_action,
    robocasa_handle_geometry_names,
    robocasa_main_handle_geometry,
    write_solid_png,
)


class _Model:
    geom_names = (
        "drawer_door_handle_handle",
        "drawer_door_handle_handle_visual",
        "drawer_door_handle_connector",
        "other",
    )
    geom_contype = (1, 0, 1, 1)

    def geom_name2id(self, name: str) -> int:
        return self.geom_names.index(name)


def test_minimal_scene_uses_only_explicit_texture_and_no_objects(tmp_path) -> None:
    texture = write_solid_png(tmp_path / "textures" / "solid.png")
    assert texture.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    layout, style = minimal_drawer_scene(texture)
    fixtures = (
        layout["room"]["floor"]
        + layout["main_group"]["bottom_row_cabinets"]
    )
    assert {fixture["type"] for fixture in fixtures} == {"floor", "drawer"}
    assert all(str(texture) in str(fixture) for fixture in fixtures)
    assert style == {"floor": "default", "cabinet": "default"}


def test_handle_resolution_excludes_visual_geometries() -> None:
    names = robocasa_handle_geometry_names(_Model(), "drawer")
    assert names == (
        "drawer_door_handle_handle",
        "drawer_door_handle_connector",
    )
    assert robocasa_main_handle_geometry(names) == "drawer_door_handle_handle"


def test_mujoco_cylinder_size_and_mobile_action_padding() -> None:
    assert mujoco_geom_half_size((0.01, 0.1, 0.0), 5) == pytest.approx(
        (0.01, 0.01, 0.1)
    )
    padded = pad_arm_action(range(7), 12)
    assert isinstance(padded, list)
    assert padded == pytest.approx(
        tuple(range(7)) + (0.0,) * 5
    )
    with pytest.raises(ValueError, match="smaller"):
        pad_arm_action(range(7), 6)


def test_preflight_module_import_does_not_require_torch() -> None:
    code = """
import builtins
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise RuntimeError('torch import was attempted')
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
import metattt.evaluation.robocasa_preflight
print('lightweight-import-ok')
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == "lightweight-import-ok"
