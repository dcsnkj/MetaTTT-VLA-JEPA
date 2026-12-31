"""CPU preflight for the two frozen Stage 1 shifts in a real LIBERO env."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shift-catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=3)
    parser.add_argument("--init-state-id", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--expected-project-revision", required=True)
    parser.add_argument("--libero-python-path", action="append", type=Path, default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite shift preflight: {args.output}")
    project_root = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != args.expected_project_revision:
        raise RuntimeError("shift preflight revision differs from the expected revision")
    if subprocess.check_output(
        ["git", "-C", str(project_root), "status", "--short"], text=True
    ).strip():
        raise RuntimeError("shift preflight worktree must be clean")
    for path in args.libero_python_path:
        resolved = str(path.resolve(strict=True))
        if resolved not in sys.path:
            sys.path.append(resolved)
    config_root = os.environ.get("LIBERO_CONFIG_PATH")
    if not config_root:
        raise RuntimeError("LIBERO_CONFIG_PATH must be worker scoped")
    from metattt.evaluation.libero_config import prepare_libero_config

    prepare_libero_config(
        dependency_roots=[path.resolve() for path in args.libero_python_path],
        config_root=Path(config_root),
        dataset_root=Path(os.environ["LIBERO_DATASET_PATH"]),
    )
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    from metattt.evaluation.stage1_misleading import sha256_file
    from metattt.evaluation.stage1_shifts import (
        apply_stage1_visual_shift,
        canonical_shift_catalog_sha256,
        shift_by_id,
        validate_stage1_shift_catalog,
    )

    catalog = json.loads(args.shift_catalog.read_text(encoding="utf-8"))
    violations = validate_stage1_shift_catalog(catalog)
    if violations:
        raise ValueError("invalid shift catalog: " + "; ".join(violations))
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    states = suite.get_task_init_states(args.task_id)
    env = OffScreenRenderEnv(
        bddl_file_name=suite.get_task_bddl_file_path(args.task_id),
        camera_heights=256,
        camera_widths=256,
        ignore_done=True,
    )
    try:
        env.seed(args.seed)
        env.reset()
        observation = env.set_init_state(states[args.init_state_id])
        agent = np.rot90(np.asarray(observation["agentview_image"]), 2).copy()
        wrist = np.rot90(np.asarray(observation["robot0_eye_in_hand_image"]), 2).copy()
        wrist_before = wrist.copy()
        camera_shift = shift_by_id(catalog, "camera-wrist-darken-76-v1")
        shifted = apply_stage1_visual_shift(
            agent, wrist, mode=camera_shift["visual_shift"]["mode"]
        )
        expected_wrist = np.floor_divide(
            wrist.astype(np.uint16) * 24, 100
        ).astype(wrist.dtype)
        dynamics = shift_by_id(
            catalog, "dynamics-stable-grasp-open-hold-20-v1"
        )
        passed = bool(
            shifted.applied
            and np.array_equal(shifted.agent_image, agent)
            and np.array_equal(shifted.wrist_image, expected_wrist)
            and np.array_equal(wrist, wrist_before)
            and dynamics["contact_action_perturbation"]
            == {
                "mode": "hold_open_after_contact_and_stable_grasp",
                "steps": 20,
            }
            and dynamics["expected_phase"] == "manipulate"
            and camera_shift["expected_phase"] == "any"
            and dynamics["evaluation_horizon_policy_steps"] == 120
            and camera_shift["evaluation_horizon_policy_steps"] == 120
        )
        report = {
            "schema_version": 1,
            "run_kind": "real_libero_stage1_shift_preflight",
            "validation_passed": passed,
            "project_revision": revision,
            "environment": {
                "suite": args.suite,
                "task_id": args.task_id,
                "init_state_id": args.init_state_id,
                "seed": args.seed,
                "instruction": task.language,
            },
            "shift_catalog_sha256": canonical_shift_catalog_sha256(catalog),
            "shift_catalog_file_sha256": sha256_file(args.shift_catalog),
            "camera_shift": shifted.report(),
            "dynamics_shift": dynamics,
            "claim_boundary": "This verifies real-observation shift injection only; it is not a policy outcome or Stage 1 go/no-go result.",
        }
    finally:
        env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["validation_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
