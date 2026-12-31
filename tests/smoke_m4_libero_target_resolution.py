"""Audit target-object resolution against installed LIBERO BDDL tasks.

This smoke does not create MuJoCo environments. It uses LIBERO's real benchmark
registry and BDDL parser, then verifies that MetaTTT either resolves one target
or explicitly requires an active subgoal for a multi-target task.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suites",
        nargs="+",
        default=(
            "libero_spatial",
            "libero_object",
            "libero_goal",
            "libero_10",
            "libero_90",
        ),
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from libero.libero import benchmark
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    from metattt.diagnostics import resolve_libero_target_object

    benchmark_dict = benchmark.get_benchmark_dict()
    records = []
    auto_resolved = 0
    active_goal_required = 0
    for suite_name in args.suites:
        if suite_name not in benchmark_dict:
            raise KeyError(f"unknown LIBERO suite: {suite_name}")
        suite = benchmark_dict[suite_name]()
        for task_id in range(suite.n_tasks):
            task = suite.get_task(task_id)
            problem_info = robosuite_parse_problem(
                suite.get_task_bddl_file_path(task_id)
            )
            try:
                resolution = resolve_libero_target_object(problem_info)
            except ValueError as error:
                if "multiple manipulated target candidates" not in str(error):
                    raise
                per_goal = tuple(
                    resolve_libero_target_object(
                        problem_info,
                        active_goal_index=goal_index,
                    )
                    for goal_index in range(len(problem_info["goal_state"]))
                )
                candidates = tuple(
                    dict.fromkeys(item.target_object for item in per_goal)
                )
                if len(candidates) < 2:
                    raise AssertionError(
                        "resolver reported ambiguity without multiple target objects"
                    )
                active_goal_required += 1
                records.append(
                    {
                        "suite": suite_name,
                        "task_id": task_id,
                        "instruction": task.language,
                        "status": "active_goal_required",
                        "targets_by_goal": [item.target_object for item in per_goal],
                        "goal_predicates": [
                            item.goal_predicate for item in per_goal
                        ],
                    }
                )
            else:
                auto_resolved += 1
                records.append(
                    {
                        "suite": suite_name,
                        "task_id": task_id,
                        "instruction": task.language,
                        "status": "auto_resolved",
                        "target_object": resolution.target_object,
                        "object_label": resolution.object_label,
                        "goal_predicate": resolution.goal_predicate,
                    }
                )

    result = {
        "suites": list(args.suites),
        "total_tasks": len(records),
        "auto_resolved_tasks": auto_resolved,
        "active_goal_required_tasks": active_goal_required,
        "errors": 0,
        "scope": "real LIBERO registry/BDDL audit; no simulator rollout",
        "records": records,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized, flush=True)


if __name__ == "__main__":
    main()
