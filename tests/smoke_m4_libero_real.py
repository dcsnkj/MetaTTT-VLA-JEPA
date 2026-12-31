"""Run the M4 oracle against a real LIBERO MuJoCo environment.

This smoke test intentionally uses a small deterministic Cartesian controller,
not a learned policy. It validates the simulator API and diagnosis data path;
it does not measure policy success or support a MetaTTT effectiveness claim.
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
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-state-id", type=int, default=0)
    parser.add_argument("--active-goal-index", type=int)
    parser.add_argument(
        "--target-object",
        help="explicit audited override; default resolves the active BDDL goal subject",
    )
    parser.add_argument("--max-steps", type=int, default=70)
    parser.add_argument(
        "--camera-size",
        type=int,
        default=64,
        help="square agent-view resolution; use 256 for manual boundary review",
    )
    parser.add_argument(
        "--capture-dir",
        type=Path,
        help="optional empty directory for per-step RGB frames and capture metadata",
    )
    parser.add_argument(
        "--transition-radius",
        type=int,
        default=4,
        help="number of saved frames before and after each phase transition",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _prepare_capture_directory(capture_dir: Path | None) -> Path | None:
    if capture_dir is None:
        return None
    if capture_dir.exists() and any(capture_dir.iterdir()):
        raise FileExistsError(
            f"--capture-dir must be empty to avoid overwriting review evidence: {capture_dir}"
        )
    frame_dir = capture_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    return frame_dir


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


def _make_action(
    observation: dict[str, Any],
    *,
    target_position: Any,
    approach_direction: Any,
    hover_tolerance: float,
    contact_offset: float,
    mode: str,
) -> tuple[np.ndarray, str]:
    eef = np.asarray(observation["robot0_eef_pos"], dtype=np.float64)
    obj = np.asarray(target_position, dtype=np.float64)
    action = np.zeros(7, dtype=np.float32)
    action[-1] = 1.0 if mode == "close" else -1.0
    if mode == "settle":
        return action, mode

    offset = 0.10 if mode == "hover" else contact_offset
    target = obj + np.asarray(approach_direction, dtype=np.float64) * offset
    error = target - eef
    limit = 1.0 if mode == "hover" else 0.45
    action[:3] = np.clip(error / 0.05, -limit, limit)
    if mode == "hover" and np.linalg.norm(error) < hover_tolerance:
        mode = "descend"
    elif mode == "descend" and np.linalg.norm(error) < 0.012:
        # Wide bowls contact the open fingers, while narrow packages may fit
        # between them. Closing only after reaching the target makes the API
        # smoke useful across both geometries without turning it into a policy.
        mode = "close"
    return action, mode


def main() -> None:
    args = parse_args()
    if args.max_steps < 10:
        raise ValueError("--max-steps must be at least 10")
    if args.camera_size < 32:
        raise ValueError("--camera-size must be at least 32")
    if args.transition_radius < 0:
        raise ValueError("--transition-radius must be non-negative")
    frame_dir = _prepare_capture_directory(args.capture_dir)

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    from metattt.diagnostics import (
        LiberoOracleAdapter,
        OraclePhaseMonitor,
        SimulatorOracleAdapterConfig,
        resolve_libero_interaction_target,
        resolve_libero_target_object,
    )

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    init_states = suite.get_task_init_states(args.task_id)
    if not 0 <= args.init_state_id < len(init_states):
        raise IndexError("--init-state-id is out of range")

    problem_info = robosuite_parse_problem(suite.get_task_bddl_file_path(args.task_id))
    resolution_kwargs = {
        "active_goal_index": args.active_goal_index,
        "target_override": args.target_object,
    }
    target_resolution = resolve_libero_target_object(
        problem_info,
        **resolution_kwargs,
    )

    episode_id = (
        f"real-{args.suite}-{args.task_id}-init-{args.init_state_id}"
    )
    monitor = OraclePhaseMonitor(episode_id=episode_id, instruction=task.language)
    env = OffScreenRenderEnv(
        bddl_file_name=suite.get_task_bddl_file_path(args.task_id),
        camera_heights=args.camera_size,
        camera_widths=args.camera_size,
        ignore_done=True,
    )

    started = time.perf_counter()
    trace: list[dict[str, Any]] = []
    step_trace: list[dict[str, Any]] = []
    phase_transitions: list[dict[str, Any]] = []
    mode = "settle"
    contact_seen = False
    contact_start_phase: str | None = None
    steps_after_contact = 0
    previous_phase: str | None = None
    try:
        env.seed(0)
        env.reset()
        observation = env.set_init_state(init_states[args.init_state_id])
        target_resolution = resolve_libero_target_object(
            problem_info,
            observation_keys=observation,
            **resolution_kwargs,
        )
        interaction_target = resolve_libero_interaction_target(
            env,
            target_resolution,
        )
        target_object = target_resolution.target_object
        required_keys = {
            "robot0_eef_pos",
            "robot0_gripper_qpos",
            "agentview_image",
        }
        missing = required_keys.difference(observation)
        if missing:
            raise AssertionError(f"real LIBERO observation is missing keys: {sorted(missing)}")
        adapter = LiberoOracleAdapter(
            SimulatorOracleAdapterConfig(
                target_object=target_object,
                object_label=target_resolution.object_label,
                action_semantics=(
                    target_resolution.goal_predicate[0]
                    if target_resolution.goal_predicate is not None
                    else "contact",
                ),
                target_geometry_names=interaction_target.contact_geometries,
                target_position_geometry_name=(
                    interaction_target.position_geometry_name
                ),
            )
        )
        initial_target_position = adapter.target_position(env, observation)
        if initial_target_position is None:
            raise AssertionError("real LIBERO target position could not be resolved")
        if interaction_target.is_articulated:
            approach_direction = np.asarray(
                observation["robot0_eef_pos"], dtype=np.float64
            ) - np.asarray(initial_target_position, dtype=np.float64)
            direction_norm = np.linalg.norm(approach_direction)
            if direction_norm <= 1e-8:
                raise AssertionError("fixture approach direction is degenerate")
            approach_direction /= direction_norm
        else:
            approach_direction = np.array([0.0, 0.0, 1.0])

        for step_index in range(args.max_steps):
            if step_index >= 10 and mode == "settle":
                mode = "hover"
            target_position = adapter.target_position(env, observation)
            if target_position is None:
                raise AssertionError("real LIBERO target position could not be resolved")
            action, mode = _make_action(
                observation,
                target_position=target_position,
                approach_direction=approach_direction,
                # Vertical fixture fronts can block the fixed-orientation smoke
                # controller before the free-space hover target is exact.
                hover_tolerance=0.06 if interaction_target.is_articulated else 0.012,
                contact_offset=0.015 if interaction_target.is_articulated else 0.025,
                mode=mode,
            )
            observation, reward, done, info = env.step(action)
            reduced = adapter.observe(
                env,
                observation,
                episode_id=episode_id,
                step_index=step_index,
                action=action,
                info=info,
            )
            diagnosis = monitor.update(reduced)

            frame_file: str | None = None
            if frame_dir is not None:
                frame_path = frame_dir / f"step_{step_index:04d}.png"
                _save_rgb_frame(observation["agentview_image"], frame_path)
                frame_file = frame_path.relative_to(args.capture_dir).as_posix()

            for name in (
                "eef_object_distance",
                "object_speed",
                "target_contact",
                "gripper_closed",
                "stable_grasp",
                "task_success",
            ):
                if getattr(reduced, name) is None:
                    raise AssertionError(f"real LIBERO adapter did not resolve {name}")
            if diagnosis.should_adapt and diagnosis.retrieval_phases != (
                diagnosis.phase_name,
            ):
                raise AssertionError("accepted diagnosis escaped its single phase")

            first_contact = bool(reduced.target_contact) and not contact_seen
            if first_contact:
                contact_seen = True
                contact_start_phase = diagnosis.phase_name
            if contact_seen:
                steps_after_contact += 1
            step_record = {
                "step": step_index,
                "mode": mode,
                "phase": diagnosis.phase_name,
                "phase_confidence": diagnosis.confidence,
                "phase_distribution": {
                    name: float(probability)
                    for name, probability in zip(
                        diagnosis.phase_names,
                        diagnosis.phase_distribution,
                    )
                },
                "target_contact": reduced.target_contact,
                "stable_grasp": reduced.stable_grasp,
                "gripper_closed": reduced.gripper_closed,
                "task_success": reduced.task_success,
                "eef_object_distance": reduced.eef_object_distance,
                "object_speed": reduced.object_speed,
                "reward": float(reward),
                "done": bool(done),
                "frame_file": frame_file,
            }
            step_trace.append(step_record)
            if previous_phase is not None and diagnosis.phase_name != previous_phase:
                phase_transitions.append(
                    {
                        "step": step_index,
                        "from_phase": previous_phase,
                        "to_phase": diagnosis.phase_name,
                    }
                )
            if first_contact or diagnosis.phase_name != previous_phase:
                trace.append(step_record)
            previous_phase = diagnosis.phase_name
            if steps_after_contact >= 3:
                break
    finally:
        env.close()

    if not contact_seen:
        raise AssertionError("deterministic controller did not reach real target contact")
    if contact_start_phase != "contact":
        raise AssertionError(
            "first real target contact must be represented by a contact-phase step; "
            f"got {contact_start_phase!r}"
        )
    if not monitor.contact_events:
        raise AssertionError("real target contact did not create a contact event")

    transition_neighborhoods = []
    recorded_steps = {record["step"] for record in step_trace}
    for transition in phase_transitions:
        transition_step = transition["step"]
        frame_steps = [
            step
            for step in range(
                transition_step - args.transition_radius,
                transition_step + args.transition_radius + 1,
            )
            if step in recorded_steps
        ]
        transition_neighborhoods.append(
            {
                **transition,
                "frame_steps": frame_steps,
                "frame_files": [f"frames/step_{step:04d}.png" for step in frame_steps]
                if frame_dir is not None
                else [],
            }
        )

    result = {
        "episode_id": episode_id,
        "environment": "real LIBERO OffScreenRenderEnv",
        "suite": args.suite,
        "task_id": args.task_id,
        "task_name": task.name,
        "instruction": task.language,
        "init_state_id": args.init_state_id,
        "target_object": target_resolution.target_object,
        "target_resolution": {
            "source": target_resolution.source,
            "object_label": target_resolution.object_label,
            "goal_index": target_resolution.goal_index,
            "goal_predicate": target_resolution.goal_predicate,
            "candidate_objects": target_resolution.candidate_objects,
            "position_key": target_resolution.position_key,
        },
        "interaction_target": {
            "goal_site_name": interaction_target.goal_site_name,
            "joint_names": interaction_target.joint_names,
            "body_names": interaction_target.body_names,
            "contact_geometries": interaction_target.contact_geometries,
            "position_geometry_name": interaction_target.position_geometry_name,
            "position_source": interaction_target.position_source,
            "is_articulated": interaction_target.is_articulated,
        },
        "observation_key_count": len(observation),
        "contact_seen": contact_seen,
        "contact_start_phase": contact_start_phase,
        "contact_events": [
            {
                "start_step": event.start_step,
                "end_step": event.end_step,
                "end_reason": event.end_reason,
            }
            for event in monitor.contact_events
        ],
        "trace": trace,
        "steps": step_trace,
        "phase_transitions": phase_transitions,
        "transition_neighborhoods": transition_neighborhoods,
        "capture": {
            "enabled": frame_dir is not None,
            "camera_size": args.camera_size,
            "directory": str(args.capture_dir) if args.capture_dir is not None else None,
            "frame_count": len(step_trace) if frame_dir is not None else 0,
            "annotation_note": (
                "RGB frames are raw review evidence; oracle phase labels are stored separately in steps"
            ),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "scope": "simulator/API smoke only; not a policy-success experiment",
    }
    serialized = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    if args.capture_dir is not None:
        (args.capture_dir / "capture.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized, flush=True)


if __name__ == "__main__":
    main()
