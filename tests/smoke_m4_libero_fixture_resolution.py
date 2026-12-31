"""Resolve articulated LIBERO goal parts in real MuJoCo environments.

This smoke verifies fixture goal -> joint -> body -> collision-geometry mapping.
It does not run a learned policy or claim that the deterministic contact
controller can open, close, or turn the selected fixture.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path


DEFAULT_CASES = (
    ("libero_goal", 0),  # middle cabinet drawer region
    ("libero_goal", 7),  # stove button joint
    ("libero_90", 35),  # microwave door joint
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-state-id", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    from metattt.diagnostics import (
        LiberoOracleAdapter,
        SimulatorOracleAdapterConfig,
        resolve_libero_interaction_target,
        resolve_libero_target_object,
    )

    started = time.perf_counter()
    records = []
    for suite_name, task_id in DEFAULT_CASES:
        suite = benchmark.get_benchmark_dict()[suite_name]()
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        if not 0 <= args.init_state_id < len(init_states):
            raise IndexError("--init-state-id is out of range")
        bddl_path = suite.get_task_bddl_file_path(task_id)
        problem_info = robosuite_parse_problem(bddl_path)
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
                observation_keys=observation,
            )
            interaction = resolve_libero_interaction_target(env, resolution)
            if not interaction.is_articulated:
                raise AssertionError(
                    "fixture audit case did not resolve an articulated part"
                )
            if len(interaction.joint_names) != 1 or not interaction.contact_geometries:
                raise AssertionError(
                    "fixture audit did not resolve one joint with collision geoms"
                )
            if interaction.position_geometry_name not in interaction.contact_geometries:
                raise AssertionError(
                    "fixture position geometry escaped the target joint body"
                )

            adapter = LiberoOracleAdapter(
                SimulatorOracleAdapterConfig(
                    target_object=resolution.target_object,
                    object_label=resolution.object_label,
                    action_semantics=(resolution.goal_predicate[0],),
                    target_geometry_names=interaction.contact_geometries,
                    target_position_geometry_name=(
                        interaction.position_geometry_name
                    ),
                )
            )
            target_position = adapter.target_position(env, observation)
            reduced = adapter.observe(
                env,
                observation,
                episode_id=f"fixture-{suite_name}-{task_id}",
                step_index=0,
            )
            for name in (
                "eef_object_distance",
                "object_speed",
                "target_contact",
                "stable_grasp",
                "task_success",
            ):
                if getattr(reduced, name) is None:
                    raise AssertionError(f"fixture adapter did not resolve {name}")
            records.append(
                {
                    "suite": suite_name,
                    "task_id": task_id,
                    "instruction": task.language,
                    "target_object": resolution.target_object,
                    "goal_predicate": resolution.goal_predicate,
                    "interaction": asdict(interaction),
                    "target_position": target_position,
                    "initial_eef_distance": reduced.eef_object_distance,
                    "initial_target_contact": reduced.target_contact,
                    "initial_stable_grasp": reduced.stable_grasp,
                    "initial_task_success": reduced.task_success,
                }
            )
        finally:
            env.close()

    result = {
        "case_count": len(records),
        "records": records,
        "elapsed_seconds": time.perf_counter() - started,
        "scope": (
            "real LIBERO fixture joint/body/contact-geometry mapping smoke; "
            "not policy success or fixture manipulation"
        ),
    }
    serialized = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized, flush=True)


if __name__ == "__main__":
    main()
