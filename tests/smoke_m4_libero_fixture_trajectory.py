"""Run a deterministic handle-aligned slide-fixture trajectory in real LIBERO.

This is a privileged simulator/oracle smoke test, not a learned policy.  A
successful run must contact the active joint part, expose a contact phase, and
move the selected joint by a configured minimum distance.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-state-id", type=int, default=0)
    parser.add_argument("--active-goal-index", type=int)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--camera-size", type=int, default=128)
    parser.add_argument("--required-joint-travel", type=float, default=0.03)
    parser.add_argument("--close-steps", type=int, default=12)
    parser.add_argument("--pull-steps", type=int, default=60)
    parser.add_argument("--pull-distance", type=float, default=0.12)
    parser.add_argument("--max-regrasp-attempts", type=int, default=3)
    parser.add_argument("--contact-loss-patience", type=int, default=5)
    parser.add_argument("--require-task-success", action="store_true")
    parser.add_argument("--capture-dir", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _save_rgb_frame(frame: Any, path: Path) -> None:
    from PIL import Image

    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"agentview_image must be HxWx3, got {array.shape}")
    if np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if float(array.max(initial=0.0)) <= 1.0 else 1.0
        array = np.clip(array * scale, 0, 255).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    Image.fromarray(array).save(path)


def _prepare_capture_directory(capture_dir: Path | None) -> Path | None:
    if capture_dir is None:
        return None
    if capture_dir.exists() and any(capture_dir.iterdir()):
        raise FileExistsError("--capture-dir must be empty")
    frame_dir = capture_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    return frame_dir


def _geom_name(model: Any, geom_id: int) -> str:
    value = model.geom_id2name(int(geom_id))
    return f"unnamed_geom_{geom_id}" if value is None else str(value)


def _target_contacts(sim: Any, target_geometries: set[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for contact_index in range(int(sim.data.ncon)):
        contact = sim.data.contact[contact_index]
        first = _geom_name(sim.model, int(contact.geom1))
        second = _geom_name(sim.model, int(contact.geom2))
        if first not in target_geometries and second not in target_geometries:
            continue
        records.append(
            {
                "geom1": first,
                "geom2": second,
                "distance": float(contact.dist),
            }
        )
    return records


def main() -> None:
    args = parse_args()
    if args.max_steps < 20:
        raise ValueError("--max-steps must be at least 20")
    if args.camera_size < 32:
        raise ValueError("--camera-size must be at least 32")
    frame_dir = _prepare_capture_directory(args.capture_dir)

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    import robosuite.utils.transform_utils as transform_utils

    from metattt.diagnostics import (
        FixtureGeometry,
        LiberoOracleAdapter,
        OraclePhaseMonitor,
        SimulatorOracleAdapterConfig,
        SlideFixtureTrajectory,
        SlideTrajectoryConfig,
        handle_grasp_orientation,
        open_slide_direction,
        project_grasp_point_on_handle,
        resolve_libero_interaction_target,
        resolve_libero_target_object,
        select_slide_handle_geometry,
    )

    started = time.perf_counter()
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    init_states = suite.get_task_init_states(args.task_id)
    if not 0 <= args.init_state_id < len(init_states):
        raise IndexError("--init-state-id is out of range")
    bddl_path = suite.get_task_bddl_file_path(args.task_id)
    problem_info = robosuite_parse_problem(bddl_path)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=args.camera_size,
        camera_widths=args.camera_size,
        ignore_done=True,
    )
    episode_id = f"fixture-{args.suite}-{args.task_id}-init-{args.init_state_id}"
    monitor = OraclePhaseMonitor(episode_id=episode_id, instruction=task.language)
    steps: list[dict[str, Any]] = []
    target_contact_seen = False
    handle_contact_seen = False
    task_success_seen = False
    phase_names_seen: list[str] = []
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
        if len(interaction.joint_names) != 1:
            raise AssertionError("fixture trajectory requires exactly one target joint")
        sim = env.env.sim
        joint_name = interaction.joint_names[0]
        joint_id = int(sim.model.joint_name2id(joint_name))
        joint_type = int(sim.model.jnt_type[joint_id])
        if joint_type != 2:
            raise AssertionError("fixture trajectory currently supports slide joints only")
        qpos_address = int(sim.model.jnt_qposadr[joint_id])
        initial_joint_qpos = float(sim.data.qpos[qpos_address])
        body_id = int(sim.model.jnt_bodyid[joint_id])
        local_axis = np.asarray(sim.model.jnt_axis[joint_id], dtype=np.float64)
        body_rotation = np.asarray(sim.data.body_xmat[body_id], dtype=np.float64).reshape(3, 3)
        world_axis = body_rotation @ local_axis
        joint_range = np.asarray(sim.model.jnt_range[joint_id], dtype=np.float64)
        pull_direction = open_slide_direction(
            world_axis,
            qpos=initial_joint_qpos,
            joint_range=joint_range,
        )

        geometries = []
        for geom_name in interaction.contact_geometries:
            geom_id = int(sim.model.geom_name2id(geom_name))
            geometries.append(
                FixtureGeometry(
                    name=geom_name,
                    position=np.asarray(sim.data.geom_xpos[geom_id], dtype=np.float64),
                    rotation=np.asarray(sim.data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3),
                    half_size=np.asarray(sim.model.geom_size[geom_id], dtype=np.float64),
                    geom_type=str(int(sim.model.geom_type[geom_id])),
                )
            )
        handle = select_slide_handle_geometry(
            geometries,
            pull_direction=pull_direction,
        )
        initial_eef_rotation = transform_utils.quat2mat(
            np.asarray(observation["robot0_eef_quat"], dtype=np.float64)
        )
        desired_orientation = handle_grasp_orientation(
            handle.longest_world_axis,
            pull_direction=pull_direction,
            current_x_axis=initial_eef_rotation[:, 0],
        )
        config = SlideTrajectoryConfig(
            required_joint_travel=args.required_joint_travel,
            close_steps=args.close_steps,
            pull_steps=args.pull_steps,
            pull_distance=args.pull_distance,
            max_regrasp_attempts=args.max_regrasp_attempts,
            contact_loss_patience=args.contact_loss_patience,
        )
        controller = SlideFixtureTrajectory(
            pull_direction=pull_direction,
            desired_orientation=desired_orientation,
            initial_joint_qpos=initial_joint_qpos,
            config=config,
        )
        adapter = LiberoOracleAdapter(
            SimulatorOracleAdapterConfig(
                target_object=resolution.target_object,
                object_label=resolution.object_label,
                action_semantics=(resolution.goal_predicate[0],),
                target_geometry_names=interaction.contact_geometries,
                target_position_geometry_name=handle.name,
            )
        )
        target_set = set(interaction.contact_geometries)
        grasp_point_offset: np.ndarray | None = None
        previous_target_contact = False

        for step_index in range(args.max_steps):
            eef_rotation = transform_utils.quat2mat(
                np.asarray(observation["robot0_eef_quat"], dtype=np.float64)
            )
            target_position = np.asarray(
                sim.data.get_geom_xpos(handle.name),
                dtype=np.float64,
            )
            if controller.mode in {"advance", "close", "pull", "done"}:
                if grasp_point_offset is None:
                    _, grasp_point_offset = project_grasp_point_on_handle(
                        handle,
                        observation["robot0_eef_pos"],
                    )
                target_position = target_position + grasp_point_offset
            joint_qpos = float(sim.data.qpos[qpos_address])
            trajectory_step = controller.step(
                eef_position=observation["robot0_eef_pos"],
                eef_rotation=eef_rotation,
                target_position=target_position,
                target_contact=previous_target_contact,
                joint_qpos=joint_qpos,
            )
            observation, reward, done, info = env.step(trajectory_step.action)
            after_qpos = float(sim.data.qpos[qpos_address])
            reduced = adapter.observe(
                env,
                observation,
                episode_id=episode_id,
                step_index=step_index,
                action=trajectory_step.action,
                info=info,
            )
            diagnosis = monitor.update(reduced)
            if diagnosis.phase_name not in phase_names_seen:
                phase_names_seen.append(diagnosis.phase_name)
            contacts = _target_contacts(sim, target_set)
            part_contact = bool(reduced.target_contact)
            previous_target_contact = part_contact
            handle_contact = any(
                handle.name in (record["geom1"], record["geom2"])
                for record in contacts
            )
            target_contact_seen = target_contact_seen or part_contact
            handle_contact_seen = handle_contact_seen or handle_contact
            task_success_seen = task_success_seen or bool(reduced.task_success)

            frame_file = None
            if frame_dir is not None:
                frame_path = frame_dir / f"step_{step_index:04d}.png"
                _save_rgb_frame(observation["agentview_image"], frame_path)
                frame_file = frame_path.relative_to(args.capture_dir).as_posix()
            steps.append(
                {
                    "step": step_index,
                    "mode": trajectory_step.mode,
                    "next_mode": trajectory_step.next_mode,
                    "action": [float(value) for value in trajectory_step.action],
                    "eef_position": [
                        float(value) for value in observation["robot0_eef_pos"]
                    ],
                    "eef_quaternion_xyzw": [
                        float(value) for value in observation["robot0_eef_quat"]
                    ],
                    "target_position": [float(value) for value in target_position],
                    "position_error": trajectory_step.position_error,
                    "orientation_error": trajectory_step.orientation_error,
                    "joint_qpos": after_qpos,
                    "joint_travel": abs(after_qpos - initial_joint_qpos),
                    "regrasp_count": trajectory_step.regrasp_count,
                    "target_contact": part_contact,
                    "handle_contact": handle_contact,
                    "stable_grasp": reduced.stable_grasp,
                    "task_success": reduced.task_success,
                    "phase": diagnosis.phase_name,
                    "raw_target_contacts": contacts,
                    "reward": float(reward),
                    "done": bool(done),
                    "frame_file": frame_file,
                }
            )
            if trajectory_step.next_mode == "done":
                break

        final_joint_qpos = float(sim.data.qpos[qpos_address])
        joint_travel = abs(final_joint_qpos - initial_joint_qpos)
        result = {
            "scope": (
                "deterministic privileged simulator/oracle fixture trajectory; "
                "not learned-policy or MetaTTT effectiveness evidence"
            ),
            "episode_id": episode_id,
            "suite": args.suite,
            "task_id": args.task_id,
            "task_name": task.name,
            "instruction": task.language,
            "init_state_id": args.init_state_id,
            "target_object": resolution.target_object,
            "goal_predicate": resolution.goal_predicate,
            "joint": {
                "name": joint_name,
                "type": "slide",
                "range": [float(value) for value in joint_range],
                "world_axis": [float(value) for value in world_axis],
                "initial_qpos": initial_joint_qpos,
                "final_qpos": final_joint_qpos,
                "travel": joint_travel,
            },
            "handle_geometry": handle.name,
            "handle_position_initial": [float(value) for value in handle.position],
            "handle_half_size": [float(value) for value in handle.half_size],
            "grasp_point_offset": (
                None
                if grasp_point_offset is None
                else [float(value) for value in grasp_point_offset]
            ),
            "pull_direction": [float(value) for value in pull_direction],
            "desired_eef_rotation_row_major": [
                float(value) for value in desired_orientation.reshape(-1)
            ],
            "target_contact_seen": target_contact_seen,
            "handle_contact_seen": handle_contact_seen,
            "task_success_seen": task_success_seen,
            "phase_names_seen": phase_names_seen,
            "contact_events": [
                {
                    "start_step": event.start_step,
                    "end_step": event.end_step,
                    "end_reason": event.end_reason,
                }
                for event in monitor.contact_events
            ],
            "steps": steps,
            "elapsed_seconds": time.perf_counter() - started,
        }
    finally:
        env.close()

    failures = []
    if not result["target_contact_seen"]:
        failures.append("active joint part was never contacted")
    if "contact" not in result["phase_names_seen"]:
        failures.append("oracle trace never entered contact")
    if result["joint"]["travel"] < args.required_joint_travel:
        failures.append(
            "joint travel was below the required threshold "
            f"({result['joint']['travel']:.6f} < {args.required_joint_travel:.6f})"
        )
    if args.require_task_success and not result["task_success_seen"]:
        failures.append("LIBERO task success predicate was never satisfied")
    result["task_success_required"] = bool(args.require_task_success)
    result["validation_passed"] = not failures
    result["validation_failures"] = failures
    serialized = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    if args.capture_dir is not None:
        (args.capture_dir / "capture.json").write_text(
            serialized + "\n",
            encoding="utf-8",
        )
    print(serialized, flush=True)
    if failures:
        raise AssertionError("; ".join(failures))


if __name__ == "__main__":
    main()
