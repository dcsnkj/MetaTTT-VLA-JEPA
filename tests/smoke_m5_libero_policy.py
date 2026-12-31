"""Run one bounded no-TTT VLA-JEPA rollout in the real LIBERO simulator.

This executable is deliberately narrower than ``examples/LIBERO/eval_libero.py``:
one task, one fixed initial state, one model process, and one structured report.
It is a learned-policy baseline, not an adaptation experiment.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


LIBERO_DUMMY_ACTION = np.asarray([0.0] * 6 + [-1.0], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-state-id", type=int, default=0)
    parser.add_argument("--active-goal-index", type=int)
    parser.add_argument("--max-policy-steps", type=int, default=250)
    parser.add_argument("--num-wait-steps", type=int, default=10)
    parser.add_argument("--camera-size", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--action-stats-key", default="franka")
    parser.add_argument("--without-state", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--capture-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--libero-python-path",
        action="append",
        type=Path,
        default=[],
        help="read-only dependency/source path appended before importing LIBERO",
    )
    return parser.parse_args()


def _prepare_outputs(output: Path, capture_dir: Path | None) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if capture_dir is not None:
        if capture_dir.exists() and any(capture_dir.iterdir()):
            raise FileExistsError(f"capture directory must be empty: {capture_dir}")
        (capture_dir / "agentview").mkdir(parents=True, exist_ok=True)
        (capture_dir / "wrist").mkdir(parents=True, exist_ok=True)


def _append_libero_paths(paths: list[Path]) -> list[str]:
    resolved: list[str] = []
    for path in paths:
        path = path.expanduser().resolve()
        if not path.is_dir():
            raise NotADirectoryError(f"LIBERO Python path does not exist: {path}")
        value = str(path)
        if value not in sys.path:
            # Appending is intentional: the model environment keeps ownership
            # of shared packages such as torch, transformers and numpy.
            sys.path.append(value)
        resolved.append(value)
    return resolved


def _git_revision(project_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _deduplicated_parameter_count(model: Any) -> int:
    seen: set[int] = set()
    total = 0
    for parameter in model.parameters():
        pointer = int(parameter.data_ptr())
        if pointer not in seen:
            seen.add(pointer)
            total += int(parameter.numel())
    return total


def _resize_rgb(image: np.ndarray, size: int) -> np.ndarray:
    import cv2

    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def _save_inputs(
    capture_dir: Path | None,
    *,
    policy_step: int,
    agent_image: np.ndarray,
    wrist_image: np.ndarray,
) -> dict[str, str]:
    if capture_dir is None:
        return {}
    from PIL import Image

    agent_relative = Path("agentview") / f"policy_{policy_step:04d}.png"
    wrist_relative = Path("wrist") / f"policy_{policy_step:04d}.png"
    Image.fromarray(agent_image).save(capture_dir / agent_relative)
    Image.fromarray(wrist_image).save(capture_dir / wrist_relative)
    return {
        "agentview": agent_relative.as_posix(),
        "wrist": wrist_relative.as_posix(),
    }


def _trace_record(
    *,
    kind: str,
    simulator_step: int,
    policy_step: int | None,
    action: np.ndarray,
    signals: Any,
    reduced: Any,
    diagnosis: Any | None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "simulator_step": simulator_step,
        "policy_step": policy_step,
        "simulator_action": action.astype(float).tolist(),
        "reward": signals.reward,
        "done": signals.done,
        "task_predicate": signals.task_predicate,
        "phase": None if diagnosis is None else diagnosis.phase_name,
        "phase_confidence": None if diagnosis is None else diagnosis.confidence,
        "should_adapt": False if diagnosis is None else diagnosis.should_adapt,
        "failure_type": None if diagnosis is None else diagnosis.failure_type,
        "target_contact": reduced.target_contact,
        "stable_grasp": reduced.stable_grasp,
        "object_speed": reduced.object_speed,
        "eef_object_distance": reduced.eef_object_distance,
    }


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    if args.max_policy_steps <= 0:
        raise ValueError("--max-policy-steps must be positive")
    if args.num_wait_steps < 0:
        raise ValueError("--num-wait-steps must be non-negative")
    if args.camera_size < 32 or args.image_size < 32:
        raise ValueError("camera and model image sizes must be at least 32")
    # Do not resolve this path before loading.  The project-owned runtime
    # checkpoint is intentionally a symlink: its sibling config.yaml rewrites
    # the released checkpoint's stale component paths to local verified assets.
    checkpoint_path = args.checkpoint.expanduser().absolute()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint_realpath = checkpoint_path.resolve(strict=True)
    _prepare_outputs(args.output, args.capture_dir)
    dependency_paths = _append_libero_paths(args.libero_python_path)

    import torch
    from PIL import Image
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
    from metattt.evaluation import (
        LiberoActionChunkBuffer,
        libero_policy_state,
        libero_step_signals,
        rotate_libero_image,
    )
    from starVLA.model.framework.base_framework import baseframework

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("the real VLA-JEPA M5 smoke requires an available C500 device")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    load_started = time.perf_counter()
    model = baseframework.from_pretrained(str(checkpoint_path))
    if not args.no_bf16:
        model = model.to(torch.bfloat16)
    model = model.to(device).eval()
    model.requires_grad_(False)
    load_seconds = time.perf_counter() - load_started

    try:
        action_statistics = model.norm_stats[args.action_stats_key]["action"]
    except KeyError as exc:
        raise KeyError(
            f"checkpoint has no action statistics for {args.action_stats_key!r}"
        ) from exc
    chunk_size = int(model.future_action_window_size) + 1
    action_buffer = LiberoActionChunkBuffer(
        chunk_size=chunk_size,
        action_statistics=action_statistics,
    )

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    initial_states = suite.get_task_init_states(args.task_id)
    if not 0 <= args.init_state_id < len(initial_states):
        raise IndexError("--init-state-id is out of range")
    bddl_path = suite.get_task_bddl_file_path(args.task_id)
    problem_info = robosuite_parse_problem(bddl_path)
    environment = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=args.camera_size,
        camera_widths=args.camera_size,
        ignore_done=True,
    )
    episode_id = f"m5-no-ttt-{args.suite}-{args.task_id}-init-{args.init_state_id}"
    trace: list[dict[str, Any]] = []
    inference_seconds: list[float] = []
    success_seen = False
    final_signals = None
    target_resolution = None
    interaction_target = None
    try:
        environment.seed(args.seed)
        environment.reset()
        observation = environment.set_init_state(initial_states[args.init_state_id])
        target_resolution = resolve_libero_target_object(
            problem_info,
            active_goal_index=args.active_goal_index,
            observation_keys=observation,
        )
        interaction_target = resolve_libero_interaction_target(
            environment, target_resolution
        )
        adapter = LiberoOracleAdapter(
            SimulatorOracleAdapterConfig(
                target_object=target_resolution.target_object,
                object_label=target_resolution.object_label,
                action_semantics=(
                    (
                        target_resolution.goal_predicate[0]
                        if target_resolution.goal_predicate is not None
                        else "contact"
                    ),
                ),
                target_geometry_names=interaction_target.contact_geometries,
                target_position_geometry_name=interaction_target.position_geometry_name,
            )
        )

        simulator_step = 0
        for wait_step in range(args.num_wait_steps):
            observation, reward, done, info = environment.step(LIBERO_DUMMY_ACTION)
            signals = libero_step_signals(environment, reward=reward, done=done)
            reduced = adapter.observe(
                environment,
                observation,
                episode_id=episode_id,
                step_index=simulator_step,
                action=LIBERO_DUMMY_ACTION,
                info=info,
            )
            trace.append(
                _trace_record(
                    kind="settle",
                    simulator_step=simulator_step,
                    policy_step=None,
                    action=LIBERO_DUMMY_ACTION,
                    signals=signals,
                    reduced=reduced,
                    # Settling is simulator setup, not policy execution.  It
                    # must not consume the oracle's phase timeout budget.
                    diagnosis=None,
                )
            )
            final_signals = signals
            success_seen = success_seen or signals.success
            simulator_step += 1

        adapter.reset_episode(episode_id)
        monitor = OraclePhaseMonitor(episode_id=episode_id, instruction=task.language)
        for policy_step in range(args.max_policy_steps):
            agent_image = _resize_rgb(
                rotate_libero_image(observation["agentview_image"]), args.image_size
            )
            wrist_image = _resize_rgb(
                rotate_libero_image(observation["robot0_eye_in_hand_image"]),
                args.image_size,
            )
            image_files = _save_inputs(
                args.capture_dir,
                policy_step=policy_step,
                agent_image=agent_image,
                wrist_image=wrist_image,
            )

            normalized_chunk = None
            inference_time = None
            state_shape = None
            if action_buffer.needs_inference:
                state = None
                if not args.without_state:
                    state = libero_policy_state(observation)[None, None, :]
                    state_shape = list(state.shape)
                inference_started = time.perf_counter()
                response = model.predict_action(
                    batch_images=[
                        [Image.fromarray(agent_image), Image.fromarray(wrist_image)]
                    ],
                    instructions=[str(task.language)],
                    state=state,
                )
                inference_time = time.perf_counter() - inference_started
                inference_seconds.append(inference_time)
                normalized_actions = np.asarray(response["normalized_actions"])
                if normalized_actions.shape != (1, chunk_size, 7):
                    raise AssertionError(
                        "real model returned unexpected normalized action shape: "
                        f"{normalized_actions.shape}"
                    )
                normalized_chunk = normalized_actions[0]

            policy_action = action_buffer.consume(normalized_chunk)
            observation, reward, done, info = environment.step(policy_action.simulator)
            signals = libero_step_signals(environment, reward=reward, done=done)
            reduced = adapter.observe(
                environment,
                observation,
                episode_id=episode_id,
                # The failure monitor clock starts with learned-policy control;
                # simulator settling above is intentionally excluded.
                step_index=policy_step,
                action=policy_action.simulator,
                info=info,
            )
            if reduced.task_success is None:
                raise AssertionError("oracle adapter did not expose the LIBERO task predicate")
            if bool(reduced.task_success) != signals.task_predicate:
                raise AssertionError("oracle adapter and direct task predicate disagree")
            diagnosis = monitor.update(reduced)
            record = _trace_record(
                kind="policy",
                simulator_step=simulator_step,
                policy_step=policy_step,
                action=policy_action.simulator,
                signals=signals,
                reduced=reduced,
                diagnosis=diagnosis,
            )
            record.update(
                {
                    "chunk_offset": policy_action.chunk_offset,
                    "inference_step": policy_action.inference_step,
                    "inference_seconds": inference_time,
                    "state_shape": state_shape,
                    "normalized_action": policy_action.normalized.astype(float).tolist(),
                    "unnormalized_action": policy_action.unnormalized.astype(float).tolist(),
                    "input_images": image_files,
                }
            )
            trace.append(record)
            final_signals = signals
            success_seen = success_seen or signals.success
            simulator_step += 1
            if policy_action.inference_step or signals.success or policy_step % 25 == 24:
                print(
                    json.dumps(
                        {
                            "policy_step": policy_step,
                            "phase": diagnosis.phase_name,
                            "task_predicate": signals.task_predicate,
                            "reward": signals.reward,
                            "inference_seconds": inference_time,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            if signals.success:
                break
    finally:
        environment.close()

    if final_signals is None or target_resolution is None or interaction_target is None:
        raise AssertionError("rollout produced no simulator steps")
    completed = time.perf_counter()
    policy_records = [record for record in trace if record["kind"] == "policy"]
    report = {
        "schema_version": 1,
        "run_kind": "learned_policy_baseline_no_ttt",
        "claim_boundary": (
            "One real-checkpoint, real-LIBERO rollout. This is not a success-rate "
            "estimate and performs no MetaTTT adaptation."
        ),
        "project_revision": _git_revision(project_root),
        "checkpoint": {
            "path": str(checkpoint_path),
            "realpath": str(checkpoint_realpath),
            "bytes": checkpoint_realpath.stat().st_size,
            "parameter_count": _deduplicated_parameter_count(model),
            "dtype": "float32" if args.no_bf16 else "bfloat16",
            "device": str(device),
            "trainable_parameters": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
        },
        "environment": {
            "suite": args.suite,
            "task_id": args.task_id,
            "init_state_id": args.init_state_id,
            "seed": args.seed,
            "instruction": task.language,
            "bddl_path": str(bddl_path),
            "target_object": target_resolution.target_object,
            "object_label": target_resolution.object_label,
            "target_resolution_source": target_resolution.source,
            "target_position_geometry": interaction_target.position_geometry_name,
            "dependency_paths": dependency_paths,
        },
        "policy_contract": {
            "chunk_size": chunk_size,
            "normalization": "min_max_continuous_binary_gripper",
            "action_stats_key": args.action_stats_key,
            "with_state": not args.without_state,
            "expected_state_shape": [1, 1, 8] if not args.without_state else None,
            "camera_rotation_degrees": 180,
            "model_image_size": [args.image_size, args.image_size],
            "ttt_enabled": False,
        },
        "outcome": {
            "success": success_seen,
            "canonical_signal": "task_predicate",
            "final_task_predicate": final_signals.task_predicate,
            "final_reward": final_signals.reward,
            "final_done": final_signals.done,
            "settle_steps": args.num_wait_steps,
            "policy_steps": len(policy_records),
            "inference_calls": len(inference_seconds),
        },
        "timing": {
            "model_load_seconds": load_seconds,
            "rollout_total_seconds": completed - started,
            "inference_seconds": inference_seconds,
            "mean_inference_seconds": (
                float(np.mean(inference_seconds)) if inference_seconds else None
            ),
            "steady_state_mean_inference_seconds": (
                float(np.mean(inference_seconds[1:]))
                if len(inference_seconds) > 1
                else None
            ),
        },
        "peak_device_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "trace": trace,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["outcome"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
