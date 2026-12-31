"""Dependency-light helpers for the minimal real RoboCasa contact smoke."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any, Sequence


def write_solid_png(
    path: str | Path,
    *,
    rgb: tuple[int, int, int] = (160, 160, 160),
) -> Path:
    """Write a deterministic 2x2 RGB PNG without an image-library dependency."""

    if len(rgb) != 3 or any(
        not isinstance(value, int) or not 0 <= value <= 255 for value in rgb
    ):
        raise ValueError("rgb must contain three integers in [0, 255]")
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    def chunk(kind: bytes, payload: bytes) -> bytes:
        checksum = zlib.crc32(kind + payload) & 0xFFFFFFFF
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", checksum)
        )

    width = height = 2
    scanline = b"\x00" + bytes(rgb) * width
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(scanline * height))
    png += chunk(b"IEND", b"")
    destination.write_bytes(png)
    return destination


def minimal_drawer_scene(
    texture_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a primitive floor-plus-drawer scene with no downloaded objects."""

    texture = str(Path(texture_path).expanduser().resolve())
    layout = {
        "room": {
            "floor": [
                {
                    "name": "floor",
                    "type": "floor",
                    "size": [3.0, 3.0, 0.02],
                    "pos": [0.0, 0.0, 0.0],
                    "texture": texture,
                }
            ]
        },
        "main_group": {
            "bottom_row_cabinets": [
                {
                    "name": "drawer",
                    "type": "drawer",
                    "size": [0.6, 0.6, 0.3],
                    "pos": [0.0, 0.0, 0.8],
                    "texture": texture,
                    "panel_type": "slab",
                    "handle_config": {"texture": texture},
                }
            ]
        },
    }
    return layout, {"floor": "default", "cabinet": "default"}


def robocasa_handle_geometry_names(model: Any, drawer_name: str) -> tuple[str, ...]:
    """Resolve collision-only handle geoms for one RoboCasa drawer."""

    if not drawer_name:
        raise ValueError("drawer_name must be non-empty")
    prefix = f"{drawer_name}_door_handle_"
    names = []
    for name in model.geom_names:
        if (
            not name
            or not str(name).startswith(prefix)
            or str(name).endswith("_visual")
        ):
            continue
        geom_id = int(model.geom_name2id(name))
        if int(model.geom_contype[geom_id]) == 0:
            continue
        names.append(str(name))
    if not names:
        raise RuntimeError(f"no collision handle geometry found for {drawer_name!r}")
    return tuple(names)


def robocasa_main_handle_geometry(names: Sequence[str]) -> str:
    """Select the bar itself rather than either connector post."""

    candidates = [
        name for name in names if str(name).endswith("_door_handle_handle")
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"expected exactly one main handle geometry, got {candidates!r}"
        )
    return str(candidates[0])


def mujoco_geom_half_size(
    size: Sequence[float],
    geom_type: int | str,
) -> tuple[float, float, float]:
    """Convert MuJoCo's packed geom_size to positive XYZ-like half extents."""

    values = tuple(float(value) for value in size)
    if len(values) < 2:
        raise ValueError("MuJoCo geom size must contain at least two values")
    if geom_type in (5, "cylinder"):
        converted = (values[0], values[0], values[1])
    elif len(values) >= 3:
        converted = values[:3]
    else:
        raise ValueError("non-cylinder MuJoCo geom size must contain three values")
    if any(value <= 0 for value in converted):
        raise ValueError("converted half extents must be positive")
    return converted


def pad_arm_action(action: Sequence[float], action_dim: int) -> list[float]:
    """Pad a seven-DoF arm/gripper action for PandaOmron's mobile body parts."""

    values = tuple(float(value) for value in action)
    if action_dim < len(values):
        raise ValueError("action_dim is smaller than the arm action")
    # robosuite's mobile-base controller normalizes this action in place, so
    # the returned container must be mutable.
    return list(values + (0.0,) * (action_dim - len(values)))
