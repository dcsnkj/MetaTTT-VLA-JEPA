"""Inspect one articulated LIBERO target without changing simulator state.

The report is diagnostic evidence for fixture trajectory design.  It records
the selected joint, every target-part collision geometry, and the robot EEF
pose after applying a fixed LIBERO initial state.  It does not execute actions
or make a policy-success claim.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


_JOINT_TYPES = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}
_GEOM_TYPES = {
    0: "plane",
    1: "hfield",
    2: "sphere",
    3: "capsule",
    4: "ellipsoid",
    5: "cylinder",
    6: "box",
    7: "mesh",
    8: "sdf",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-state-id", type=int, default=0)
    parser.add_argument("--active-goal-index", type=int)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _vector(value: Any) -> list[float]:
    return [float(item) for item in np.asarray(value).reshape(-1)]


def _name(model: Any, kind: str, item_id: int) -> str | None:
    method = getattr(model, f"{kind}_id2name", None)
    if callable(method):
        value = method(item_id)
        return None if value is None else str(value)
    names = getattr(model, f"{kind}_names", None)
    if names is None:
        return None
    value = names[item_id]
    return None if value is None else str(value)


def _joint_record(sim: Any, joint_name: str) -> dict[str, Any]:
    model = sim.model
    data = sim.data
    joint_id = int(model.joint_name2id(joint_name))
    body_id = int(model.jnt_bodyid[joint_id])
    joint_type = int(model.jnt_type[joint_id])
    qpos_address = int(model.jnt_qposadr[joint_id])
    local_axis = np.asarray(model.jnt_axis[joint_id], dtype=np.float64)
    body_rotation = np.asarray(data.body_xmat[body_id], dtype=np.float64).reshape(3, 3)
    world_axis = body_rotation @ local_axis
    return {
        "name": joint_name,
        "id": joint_id,
        "type_id": joint_type,
        "type": _JOINT_TYPES.get(joint_type, f"unknown_{joint_type}"),
        "body_id": body_id,
        "body_name": _name(model, "body", body_id),
        "qpos_address": qpos_address,
        "qpos": float(data.qpos[qpos_address]),
        "range": _vector(model.jnt_range[joint_id]),
        "limited": bool(model.jnt_limited[joint_id]),
        "local_axis": _vector(local_axis),
        "world_axis": _vector(world_axis),
        "anchor_world": _vector(data.body_xpos[body_id]),
        "body_quaternion_wxyz": _vector(data.body_xquat[body_id]),
    }


def _geom_record(sim: Any, geom_name: str, eef_position: np.ndarray) -> dict[str, Any]:
    model = sim.model
    data = sim.data
    geom_id = int(model.geom_name2id(geom_name))
    body_id = int(model.geom_bodyid[geom_id])
    position = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    geom_type = int(model.geom_type[geom_id])
    return {
        "name": geom_name,
        "id": geom_id,
        "body_id": body_id,
        "body_name": _name(model, "body", body_id),
        "type_id": geom_type,
        "type": _GEOM_TYPES.get(geom_type, f"unknown_{geom_type}"),
        "size": _vector(model.geom_size[geom_id]),
        "local_position": _vector(model.geom_pos[geom_id]),
        "local_quaternion_wxyz": _vector(model.geom_quat[geom_id]),
        "world_position": _vector(position),
        "world_rotation_row_major": _vector(data.geom_xmat[geom_id]),
        "eef_center_distance": float(np.linalg.norm(position - eef_position)),
        "contype": int(model.geom_contype[geom_id]),
        "conaffinity": int(model.geom_conaffinity[geom_id]),
        "rgba": _vector(model.geom_rgba[geom_id]),
    }


def main() -> None:
    args = parse_args()
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    from metattt.diagnostics import (
        resolve_libero_interaction_target,
        resolve_libero_target_object,
    )

    started = time.perf_counter()
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    init_states = suite.get_task_init_states(args.task_id)
    if not 0 <= args.init_state_id < len(init_states):
        raise IndexError("--init-state-id is out of range")
    bddl_path = suite.get_task_bddl_file_path(args.task_id)
    problem_info = robosuite_parse_problem(bddl_path)
    resolution = resolve_libero_target_object(
        problem_info,
        active_goal_index=args.active_goal_index,
    )
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=64,
        camera_widths=64,
        ignore_done=True,
    )
    try:
        env.seed(0)
        env.reset()
        observation = env.set_init_state(init_states[args.init_state_id])
        resolution = resolve_libero_target_object(
            problem_info,
            active_goal_index=args.active_goal_index,
            observation_keys=observation,
        )
        interaction = resolve_libero_interaction_target(env, resolution)
        if not interaction.is_articulated:
            raise AssertionError("selected LIBERO goal is not articulated")
        eef_position = np.asarray(observation["robot0_eef_pos"], dtype=np.float64)
        eef_quaternion = observation.get("robot0_eef_quat")
        sim = env.env.sim
        result = {
            "scope": "read-only fixture geometry probe; no actions or policy claim",
            "suite": args.suite,
            "task_id": args.task_id,
            "task_name": task.name,
            "instruction": task.language,
            "init_state_id": args.init_state_id,
            "goal_predicate": resolution.goal_predicate,
            "target_object": resolution.target_object,
            "goal_site_name": interaction.goal_site_name,
            "position_geometry_name": interaction.position_geometry_name,
            "eef": {
                "position": _vector(eef_position),
                "quaternion_xyzw": (
                    None if eef_quaternion is None else _vector(eef_quaternion)
                ),
            },
            "joints": [
                _joint_record(sim, joint_name)
                for joint_name in interaction.joint_names
            ],
            "geometries": sorted(
                (
                    _geom_record(sim, geom_name, eef_position)
                    for geom_name in interaction.contact_geometries
                ),
                key=lambda item: (item["eef_center_distance"], item["name"]),
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
    finally:
        env.close()

    serialized = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized, flush=True)


if __name__ == "__main__":
    main()
