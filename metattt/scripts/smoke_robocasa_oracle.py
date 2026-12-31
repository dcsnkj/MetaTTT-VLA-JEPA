"""Run a minimal real RoboCasa contact-oracle smoke without benchmark assets.

This validates RoboCasa / MuJoCo environment creation, PandaOmron control,
handle-only contact extraction, oracle phase tracing, the task predicate, and
clean shutdown. It is not an official RoboCasa benchmark or task-success run.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from metattt.evaluation.robocasa_preflight import check_robocasa_runtime
from metattt.evaluation.robocasa_smoke import (
    minimal_drawer_scene,
    mujoco_geom_half_size,
    pad_arm_action,
    robocasa_handle_geometry_names,
    robocasa_main_handle_geometry,
    write_solid_png,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path(".runtime/robocasa_minimal"),
    )
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _contact_pairs(sim: Any, target_names: set[str]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for contact_index in range(int(sim.data.ncon)):
        contact = sim.data.contact[contact_index]
        first = sim.model.geom_id2name(int(contact.geom1))
        second = sim.model.geom_id2name(int(contact.geom2))
        if first not in target_names and second not in target_names:
            continue
        pairs.append(
            {
                "geom1": first,
                "geom2": second,
                "distance": float(contact.dist),
            }
        )
    return pairs


def main() -> None:
    args = parse_args()
    if args.max_steps < 50:
        raise ValueError("--max-steps must be at least 50")

    import robocasa
    import robocasa.utils.env_utils as env_utils
    import robosuite
    import robosuite.utils.transform_utils as transform_utils
    from robocasa.environments.kitchen.atomic.kitchen_drawer import OpenDrawer
    from robocasa.models.fixtures import FixtureType

    from metattt.diagnostics import (
        FixtureGeometry,
        OraclePhaseMonitor,
        RoboCasaOracleAdapter,
        SimulatorOracleAdapterConfig,
        SlideFixtureTrajectory,
        SlideTrajectoryConfig,
        handle_grasp_orientation,
        open_slide_direction,
    )

    started = time.perf_counter()
    runtime_dir = args.runtime_dir.expanduser().resolve()
    texture = write_solid_png(runtime_dir / "textures" / "solid.png")
    layout, style = minimal_drawer_scene(texture)

    class MinimalContactOpenDrawer(OpenDrawer):
        def _get_obj_cfgs(self) -> list[dict[str, Any]]:
            return []

        def _place_robot(self) -> bool:
            position, orientation = env_utils.compute_robot_base_placement_pose(
                self,
                ref_fixture=self.drawer,
                offset=(0.0, -0.10),
            )
            self.drawer_side = "center"
            self.init_robot_base_pos_anchor = position
            self.init_robot_base_ori_anchor = orientation
            return True

    env = MinimalContactOpenDrawer(
        robots="PandaOmron",
        layout_ids=layout,
        style_ids=style,
        drawer_id=FixtureType.TOP_DRAWER,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        renderer="mujoco",
        ignore_done=True,
        horizon=args.max_steps + 10,
        seed=args.seed,
    )
    closed = False
    close_error: str | None = None
    result: dict[str, Any]
    try:
        observation = env.reset()
        sim = env.sim
        handle_names = robocasa_handle_geometry_names(sim.model, env.drawer.name)
        main_handle = robocasa_main_handle_geometry(handle_names)
        main_handle_id = int(sim.model.geom_name2id(main_handle))

        joint_name = next(
            name
            for name in sim.model.joint_names
            if name
            and name.startswith(env.drawer.name)
            and "slidejoint" in name
        )
        joint_id = int(sim.model.joint_name2id(joint_name))
        qpos_address = int(sim.model.jnt_qposadr[joint_id])
        initial_qpos = float(sim.data.qpos[qpos_address])
        joint_body_id = int(sim.model.jnt_bodyid[joint_id])
        body_rotation = np.asarray(
            sim.data.body_xmat[joint_body_id], dtype=np.float64
        ).reshape(3, 3)
        world_axis = body_rotation @ np.asarray(
            sim.model.jnt_axis[joint_id], dtype=np.float64
        )
        pull_direction = open_slide_direction(
            world_axis,
            qpos=initial_qpos,
            joint_range=np.asarray(sim.model.jnt_range[joint_id], dtype=np.float64),
        )

        handle = FixtureGeometry(
            name=main_handle,
            position=np.asarray(
                sim.data.geom_xpos[main_handle_id], dtype=np.float64
            ),
            rotation=np.asarray(
                sim.data.geom_xmat[main_handle_id], dtype=np.float64
            ).reshape(3, 3),
            half_size=np.asarray(
                mujoco_geom_half_size(
                    sim.model.geom_size[main_handle_id],
                    int(sim.model.geom_type[main_handle_id]),
                ),
                dtype=np.float64,
            ),
            geom_type="cylinder",
        )
        initial_rotation = transform_utils.quat2mat(
            np.asarray(observation["robot0_eef_quat"], dtype=np.float64)
        )
        desired_rotation = handle_grasp_orientation(
            handle.longest_world_axis,
            pull_direction=pull_direction,
            current_x_axis=initial_rotation[:, 0],
        )
        trajectory = SlideFixtureTrajectory(
            pull_direction=pull_direction,
            desired_orientation=desired_rotation,
            initial_joint_qpos=initial_qpos,
            config=SlideTrajectoryConfig(
                settle_steps=5,
                pregrasp_offset=0.08,
                pregrasp_tolerance=0.05,
                position_tolerance=0.025,
                orientation_tolerance=0.15,
            ),
        )
        episode_id = f"robocasa-minimal-contact-seed-{args.seed}"
        adapter = RoboCasaOracleAdapter(
            SimulatorOracleAdapterConfig(
                target_object=env.drawer.name,
                object_label="drawer handle",
                action_semantics=("open",),
                target_geometry_names=handle_names,
                target_position_geometry_name=main_handle,
            )
        )
        monitor = OraclePhaseMonitor(
            episode_id=episode_id,
            instruction="Open the drawer",
        )

        target_names = set(handle_names)
        target_contact_seen = False
        raw_contact_seen = False
        task_predicate_available = False
        task_success_seen = False
        phases: list[str] = []
        transitions: list[dict[str, Any]] = []
        final_reduced = None

        for step_index in range(args.max_steps):
            eef_rotation = transform_utils.quat2mat(
                np.asarray(observation["robot0_eef_quat"], dtype=np.float64)
            )
            target_position = np.asarray(
                sim.data.get_geom_xpos(main_handle), dtype=np.float64
            )
            trajectory_step = trajectory.step(
                eef_position=observation["robot0_eef_pos"],
                eef_rotation=eef_rotation,
                target_position=target_position,
                target_contact=target_contact_seen,
                joint_qpos=float(sim.data.qpos[qpos_address]),
            )
            action = pad_arm_action(trajectory_step.action, int(env.action_dim))
            observation, reward, done, info = env.step(action)
            reduced = adapter.observe(
                env,
                observation,
                episode_id=episode_id,
                step_index=step_index,
                action=action,
                info=info,
            )
            final_reduced = reduced
            diagnosis = monitor.update(reduced)
            if not phases or phases[-1] != diagnosis.phase_name:
                phases.append(diagnosis.phase_name)
                transitions.append(
                    {
                        "step": step_index,
                        "trajectory_mode": trajectory_step.mode,
                        "phase": diagnosis.phase_name,
                        "eef_object_distance": reduced.eef_object_distance,
                        "target_contact": reduced.target_contact,
                        "stable_grasp": reduced.stable_grasp,
                        "task_success": reduced.task_success,
                        "joint_qpos": float(sim.data.qpos[qpos_address]),
                    }
                )
            contacts = _contact_pairs(sim, target_names)
            target_contact_seen = target_contact_seen or bool(reduced.target_contact)
            raw_contact_seen = raw_contact_seen or bool(contacts)
            task_predicate_available = (
                task_predicate_available or reduced.task_success is not None
            )
            task_success_seen = task_success_seen or bool(reduced.task_success)
            if target_contact_seen and raw_contact_seen and "contact" in phases:
                break

        full_preflight = check_robocasa_runtime(Path(robocasa.__path__[0]).parent)
        result = {
            "scope": (
                "minimal real RoboCasa contact/API smoke using primitive fixtures; "
                "not an official asset benchmark, learned-policy run, or task-success claim"
            ),
            "episode_id": episode_id,
            "seed": args.seed,
            "robosuite_version": str(robosuite.__version__),
            "robocasa_root": str(Path(robocasa.__path__[0]).parent),
            "action_dim": int(env.action_dim),
            "steps_executed": step_index + 1,
            "target_object": env.drawer.name,
            "target_geometry_names": list(handle_names),
            "main_handle_geometry": main_handle,
            "target_contact_seen": target_contact_seen,
            "raw_mujoco_target_contact_seen": raw_contact_seen,
            "phase_names_seen": phases,
            "phase_transitions": transitions,
            "task_predicate_available": task_predicate_available,
            "task_success_seen": task_success_seen,
            "final_task_success": (
                None if final_reduced is None else final_reduced.task_success
            ),
            "joint": {
                "name": joint_name,
                "initial_qpos": initial_qpos,
                "final_qpos": float(sim.data.qpos[qpos_address]),
            },
            "full_asset_benchmark_ready": full_preflight.ready,
            "full_asset_benchmark_blockers": list(full_preflight.blockers),
            "elapsed_seconds": time.perf_counter() - started,
        }
    finally:
        try:
            env.close()
            closed = True
        except Exception as exc:  # pragma: no cover - runtime-only cleanup path
            close_error = f"{type(exc).__name__}: {exc}"

    failures = []
    if not result["target_contact_seen"]:
        failures.append("adapter never observed target handle contact")
    if not result["raw_mujoco_target_contact_seen"]:
        failures.append("MuJoCo contact buffer never contained a target handle geom")
    if "contact" not in result["phase_names_seen"]:
        failures.append("oracle trace never entered contact")
    if not result["task_predicate_available"]:
        failures.append("RoboCasa task predicate was unavailable")
    if not closed:
        failures.append(f"environment close failed: {close_error}")
    result["environment_closed"] = closed
    result["validation_passed"] = not failures
    result["validation_failures"] = failures

    serialized = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized, flush=True)
    if failures:
        raise AssertionError("; ".join(failures))


if __name__ == "__main__":
    main()
