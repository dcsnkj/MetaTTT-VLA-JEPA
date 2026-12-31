"""Resolve goal-specific LIBERO fixture joints and contact geometries."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from metattt.diagnostics.libero_target import LiberoTargetResolution
from metattt.diagnostics.fixture_trajectory import (
    FixtureGeometry,
    open_slide_direction,
    select_slide_handle_geometry,
)

_ARTICULATED_PREDICATES = frozenset({"open", "close", "turnon", "turnoff"})


@dataclass(frozen=True, slots=True)
class LiberoInteractionTarget:
    """Runtime interaction part selected for one resolved LIBERO target."""

    target_object: str
    goal_predicate: tuple[str, ...] | None
    goal_site_name: str | None
    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    contact_geometries: tuple[str, ...]
    position_geometry_name: str | None
    position_source: str

    @property
    def is_articulated(self) -> bool:
        return bool(self.joint_names)


def _unwrap_env(env: Any) -> tuple[Any, ...]:
    result: list[Any] = []
    seen: set[int] = set()
    current = env
    while current is not None and id(current) not in seen:
        result.append(current)
        seen.add(id(current))
        next_env = getattr(current, "env", None)
        if next_env is None or next_env is current:
            break
        current = next_env
    return tuple(result)


def _mapping_attr(envs: Sequence[Any], name: str) -> Mapping[str, Any]:
    for env in envs:
        value = getattr(env, name, None)
        if isinstance(value, Mapping):
            return value
    return {}


def _first_attr(envs: Sequence[Any], name: str) -> Any:
    for env in envs:
        if hasattr(env, name):
            return getattr(env, name)
    return None


def _name_to_id(model: Any, kind: str, name: str) -> int:
    method = getattr(model, f"{kind}_name2id", None)
    if not callable(method):
        raise ValueError(f"simulator model does not expose {kind}_name2id")
    try:
        result = int(method(name))
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(f"unknown LIBERO {kind} name: {name!r}") from error
    if result < 0:
        raise ValueError(f"unknown LIBERO {kind} name: {name!r}")
    return result


def _body_name(model: Any, body_id: int) -> str:
    method = getattr(model, "body_id2name", None)
    if callable(method):
        value = method(body_id)
    else:
        names = getattr(model, "body_names", None)
        if names is None:
            raise ValueError("simulator model does not expose body names")
        value = names[body_id]
    if value is None or not str(value):
        raise ValueError(f"LIBERO body {body_id} has no name")
    return str(value)


def resolve_libero_interaction_target(
    env: Any,
    resolution: LiberoTargetResolution,
) -> LiberoInteractionTarget:
    """Resolve the active joint body instead of treating a fixture as one object.

    Ordinary object goals retain the existing object/root-body path. For
    ``open``, ``close``, ``turnon``, and ``turnoff`` goals, the BDDL region's
    joint (or an unambiguous single fixture joint) is mapped to its MuJoCo body,
    and only collision geometries attached to that body are returned.
    """

    if not isinstance(resolution, LiberoTargetResolution):
        raise TypeError("resolution must be a LiberoTargetResolution")
    goal = resolution.goal_predicate
    predicate = goal[0].lower() if goal else None
    if predicate not in _ARTICULATED_PREDICATES:
        return LiberoInteractionTarget(
            target_object=resolution.target_object,
            goal_predicate=goal,
            goal_site_name=None,
            joint_names=(),
            body_names=(),
            contact_geometries=(),
            position_geometry_name=None,
            position_source=(
                "observation_position"
                if resolution.position_key is not None
                else "object_root_body"
            ),
        )

    envs = _unwrap_env(env)
    fixtures = _mapping_attr(envs, "fixtures_dict")
    fixture = fixtures.get(resolution.target_object)
    if fixture is None:
        raise ValueError(
            f"articulated LIBERO target {resolution.target_object!r} "
            "is not present in fixtures_dict"
        )

    sites = _mapping_attr(envs, "object_sites_dict")
    goal_site_name: str | None = None
    joint_names: tuple[str, ...] = ()
    if goal is not None and len(goal) >= 2:
        site_name = goal[1]
        site = sites.get(site_name)
        if site is not None:
            parent_name = getattr(site, "parent_name", None)
            if parent_name != resolution.target_object:
                raise ValueError(
                    f"goal site {site_name!r} belongs to {parent_name!r}, not "
                    f"{resolution.target_object!r}"
                )
            goal_site_name = site_name
            joint_names = tuple(
                str(name) for name in (getattr(site, "joints", ()) or ())
            )

    if not joint_names:
        joint_names = tuple(
            str(name) for name in (getattr(fixture, "joints", ()) or ())
        )
    if not joint_names:
        raise ValueError(
            f"articulated LIBERO target {resolution.target_object!r} has no joint"
        )
    if len(joint_names) != 1:
        raise ValueError(
            f"articulated LIBERO goal does not identify one joint: {joint_names!r}"
        )

    sim = _first_attr(envs, "sim")
    model = getattr(sim, "model", None)
    if model is None:
        raise ValueError("LIBERO environment does not expose sim.model")
    joint_body_ids: list[int] = []
    body_names: list[str] = []
    for joint_name in joint_names:
        joint_id = _name_to_id(model, "joint", joint_name)
        try:
            body_id = int(model.jnt_bodyid[joint_id])
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            raise ValueError(
                f"cannot resolve body for LIBERO joint {joint_name!r}"
            ) from error
        joint_body_ids.append(body_id)
        body_names.append(_body_name(model, body_id))

    contact_geometries: list[str] = []
    for raw_name in getattr(fixture, "contact_geoms", ()):
        geom_name = str(raw_name)
        geom_id = _name_to_id(model, "geom", geom_name)
        try:
            geom_body_id = int(model.geom_bodyid[geom_id])
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            raise ValueError(
                f"cannot resolve body for LIBERO geometry {geom_name!r}"
            ) from error
        if geom_body_id in joint_body_ids:
            contact_geometries.append(geom_name)
    if not contact_geometries:
        raise ValueError(
            f"LIBERO joint {joint_names[0]!r} has no fixture contact geometries"
        )

    position_geometry_name = contact_geometries[0]
    position_source = "first_joint_contact_geometry"
    robots = _first_attr(envs, "robots")
    try:
        robot = robots[0]
        site_id = getattr(robot, "eef_site_id")
        if isinstance(site_id, Mapping):
            site_id = (
                site_id["right"]
                if "right" in site_id
                else next(iter(site_id.values()))
            )
        eef_position = tuple(float(value) for value in sim.data.site_xpos[site_id][:3])
    except (AttributeError, IndexError, KeyError, StopIteration, TypeError, ValueError):
        eef_position = None
    if eef_position is not None:
        candidates: list[tuple[float, str]] = []
        for geom_name in contact_geometries:
            try:
                geom_position = tuple(
                    float(value) for value in sim.data.get_geom_xpos(geom_name)[:3]
                )
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                continue
            candidates.append((math.dist(eef_position, geom_position), geom_name))
        if candidates:
            position_geometry_name = min(candidates)[1]
            position_source = "nearest_initial_joint_contact_geometry"

    # For an opening slide joint, the closest collision box can be a mounting
    # post rather than the graspable handle.  Prefer a front-most elongated bar
    # when the real MuJoCo shape and joint arrays are available; lightweight
    # fake environments retain the deterministic fallback above.
    if predicate == "open" and len(joint_names) == 1:
        try:
            joint_id = _name_to_id(model, "joint", joint_names[0])
            if int(model.jnt_type[joint_id]) == 2:
                body_id = int(model.jnt_bodyid[joint_id])
                body_rotation = np.asarray(
                    sim.data.body_xmat[body_id], dtype=np.float64
                ).reshape(3, 3)
                world_axis = body_rotation @ np.asarray(
                    model.jnt_axis[joint_id], dtype=np.float64
                )
                qpos_address = int(model.jnt_qposadr[joint_id])
                pull_direction = open_slide_direction(
                    world_axis,
                    qpos=float(sim.data.qpos[qpos_address]),
                    joint_range=model.jnt_range[joint_id],
                )
                geometry_records = []
                for geom_name in contact_geometries:
                    geom_id = _name_to_id(model, "geom", geom_name)
                    geometry_records.append(
                        FixtureGeometry(
                            name=geom_name,
                            position=np.asarray(
                                sim.data.geom_xpos[geom_id], dtype=np.float64
                            ),
                            rotation=np.asarray(
                                sim.data.geom_xmat[geom_id], dtype=np.float64
                            ).reshape(3, 3),
                            half_size=np.asarray(
                                model.geom_size[geom_id], dtype=np.float64
                            ),
                            geom_type=str(int(model.geom_type[geom_id])),
                        )
                    )
                position_geometry_name = select_slide_handle_geometry(
                    geometry_records,
                    pull_direction=pull_direction,
                ).name
                position_source = "front_elongated_slide_handle_geometry"
        except (AttributeError, IndexError, TypeError, ValueError):
            pass

    return LiberoInteractionTarget(
        target_object=resolution.target_object,
        goal_predicate=goal,
        goal_site_name=goal_site_name,
        joint_names=joint_names,
        body_names=tuple(body_names),
        contact_geometries=tuple(contact_geometries),
        position_geometry_name=position_geometry_name,
        position_source=position_source,
    )
