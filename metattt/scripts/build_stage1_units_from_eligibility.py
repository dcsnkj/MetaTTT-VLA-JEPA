"""Derive a Stage 1 unit template from a completed outcome-blind eligibility screen.

The screen never observes task outcomes. This tool re-derives the selected units
from the frozen plan and the raw screen results, compares them with the launcher
summary, and refuses to emit a template if the two disagree. The output is a unit
template suitable for ``register_stage1_selection``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from metattt.evaluation.stage1_misleading import sha256_file

SELECTION_RULE = "first N eligible jobs per shift in frozen plan order"


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_unit_id(
    shift_id: str, suite: str, task_id: int, init_state_id: int, seed: int
) -> str:
    prefix = shift_id.split("-", 1)[0]
    suite_tag = suite.removeprefix("libero_")
    return f"{prefix}-{suite_tag}{task_id}-init{init_state_id}-seed{seed}"


def validate_inputs(
    plan: Mapping[str, Any],
    status: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> tuple[str, ...]:
    violations: list[str] = []
    if plan.get("outcome_blind") is not True or plan.get("post_selected") is not False:
        violations.append("plan: screen must be outcome-blind and not post-selected")
    if plan.get("paper_statistics_eligible") is not False:
        violations.append("plan: screen must not claim paper statistics")
    study_id = plan.get("study_id")
    if summary.get("study_id") != study_id:
        violations.append("summary: study_id differs from plan")
    if status.get("study_id") != study_id:
        violations.append("status: study_id differs from plan")
    if summary.get("outcome_blind") is not True:
        violations.append("summary: outcome_blind attestation is missing")
    if summary.get("paper_statistics_eligible") is not False:
        violations.append("summary: screen must not claim paper statistics")
    if summary.get("eligibility_passed") is not True:
        violations.append("summary: eligibility screen did not pass")
    if status.get("study_complete") is not True:
        violations.append("status: eligibility screen is incomplete")
    if status.get("failed_jobs") != 0:
        violations.append("status: eligibility screen recorded failed jobs")
    if status.get("aborted_early"):
        violations.append("status: eligibility screen aborted early")
    if summary.get("execution_revision") != plan.get("expected_project_revision"):
        violations.append("summary: execution revision differs from plan")
    if status.get("execution_revision") != plan.get("expected_project_revision"):
        violations.append("status: execution revision differs from plan")
    if status.get("plan_sha256") != summary.get("plan_sha256"):
        violations.append("status and summary disagree on the plan digest")
    if summary.get("selection_rule") != SELECTION_RULE:
        violations.append("summary: unexpected selection rule")
    return tuple(violations)


def derive_selection(
    plan: Mapping[str, Any], status: Mapping[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    minimum = plan["minimum_eligible_per_shift"]
    results = {row["job_id"]: row for row in status["results"]}
    selected: dict[str, list[dict[str, Any]]] = {}
    for shift in plan["shifts"]:
        shift_id = shift["shift_id"]
        chosen: list[dict[str, Any]] = []
        for unit in plan["candidate_units"]:
            job_id = f"{shift_id}--{unit['unit_key']}"
            row = results.get(job_id)
            if row is None:
                raise ValueError(f"status lacks planned job {job_id!r}")
            if row.get("eligible") is True:
                chosen.append(row)
            if len(chosen) == minimum:
                break
        selected[shift_id] = chosen
    return selected


def assert_selection_matches_summary(
    plan: Mapping[str, Any],
    status: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> tuple[str, ...]:
    violations: list[str] = []
    derived = derive_selection(plan, status)
    reported = summary.get("selected_units")
    if not isinstance(reported, Mapping):
        return ("summary: selected_units is missing",)
    if set(reported) != set(derived):
        violations.append("summary: selected shift set differs from the derived one")
    for shift_id, rows in derived.items():
        reported_rows = reported.get(shift_id)
        if not isinstance(reported_rows, list):
            violations.append(f"summary: selected_units[{shift_id}] is missing")
            continue
        if [row["job_id"] for row in rows] != [row.get("job_id") for row in reported_rows]:
            violations.append(
                f"summary: selected_units[{shift_id}] differs from the frozen order"
            )
    return tuple(violations)


def build_template(
    plan: Mapping[str, Any],
    status: Mapping[str, Any],
    summary: Mapping[str, Any],
    *,
    template_id: str,
    frozen_at: str,
    eligibility_plan_path: str,
    eligibility_plan_sha256: str,
    eligibility_status_path: str,
    eligibility_status_sha256: str,
    eligibility_summary_path: str,
    eligibility_summary_sha256: str,
    runtime_output_root: str,
    runtime_status_root: str,
    libero_config_root: str,
    bootstrap_seed: int,
    minimum_delta_select: float,
    require_aggregate_ci_lower_positive: bool,
) -> dict[str, Any]:
    runtime = plan["runtime"]
    selection = derive_selection(plan, status)
    units: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_env: set[tuple[Any, ...]] = set()
    for shift in plan["shifts"]:
        shift_id = shift["shift_id"]
        for row in selection[shift_id]:
            unit = {
                "unit_id": build_unit_id(
                    shift_id,
                    row["suite"],
                    row["task_id"],
                    row["init_state_id"],
                    row["seed"],
                ),
                "shift_id": shift_id,
                "suite": row["suite"],
                "task_id": row["task_id"],
                "init_state_id": row["init_state_id"],
                "action_seed": row["seed"],
            }
            key = (
                shift_id,
                row["suite"],
                row["task_id"],
                row["init_state_id"],
                row["seed"],
            )
            if unit["unit_id"] in seen_ids:
                raise ValueError(f"duplicate unit_id {unit['unit_id']!r}")
            if key in seen_env:
                raise ValueError(f"duplicate shift/environment identity {key!r}")
            seen_ids.add(unit["unit_id"])
            seen_env.add(key)
            units.append(unit)
    if not units:
        raise ValueError("eligibility screen produced no selected units")
    policy = (
        f"Units are the first {plan['minimum_eligible_per_shift']} outcome-blind "
        "eligible candidates per shift in the frozen Cartesian job order of "
        f"{Path(eligibility_plan_path).name} (SHA-256 {eligibility_plan_sha256}). "
        "Eligibility requires exact shift application and an accepted expected "
        "diagnosis; task success, reward, done and task-predicate were redacted "
        "from the screen report and trace, so unit selection cannot depend on "
        f"task outcomes. Excluded before freezing: {plan.get('exclusion_rule', 'unspecified')}"
    )
    return {
        "schema_version": 1,
        "template_id": template_id,
        "frozen_at": frozen_at,
        "outcome_blind": True,
        "post_selected": False,
        "unit_selection_policy": policy,
        "minimum_units_per_shift": plan["minimum_eligible_per_shift"],
        "minimum_delta_select": minimum_delta_select,
        "require_aggregate_ci_lower_positive": require_aggregate_ci_lower_positive,
        "bootstrap_samples": 20000,
        "bootstrap_seed": bootstrap_seed,
        "eligibility_provenance": {
            "plan_path": eligibility_plan_path,
            "plan_sha256": eligibility_plan_sha256,
            "status_path": eligibility_status_path,
            "status_sha256": eligibility_status_sha256,
            "summary_path": eligibility_summary_path,
            "summary_sha256": eligibility_summary_sha256,
            "selection_rule": summary["selection_rule"],
            "selected_job_ids": {
                shift["shift_id"]: [row["job_id"] for row in selection[shift["shift_id"]]]
                for shift in plan["shifts"]
            },
        },
        "runtime": {
            "checkpoint_path": runtime["checkpoint_path"],
            "runtime_config": runtime["runtime_config"],
            "action_stats_key": runtime["action_stats_key"],
            "max_policy_steps": runtime["max_policy_steps"],
            "num_wait_steps": runtime["num_wait_steps"],
            "num_frames": 8,
            "pre_context_frames": 8,
            "post_context_frames": 8,
            "update_steps": 3,
            "learning_rate": 1e-05,
            "libero_config_root": libero_config_root,
            "runtime_output_root": runtime_output_root,
            "runtime_status_root": runtime_status_root,
        },
        "units": units,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eligibility-plan", type=Path, required=True)
    parser.add_argument("--expected-eligibility-plan-sha256", required=True)
    parser.add_argument("--eligibility-status", type=Path, required=True)
    parser.add_argument("--expected-eligibility-status-sha256", required=True)
    parser.add_argument("--eligibility-summary", type=Path, required=True)
    parser.add_argument("--expected-eligibility-summary-sha256", required=True)
    parser.add_argument("--template-id", required=True)
    parser.add_argument("--frozen-at", required=True)
    parser.add_argument("--runtime-output-root", required=True)
    parser.add_argument("--runtime-status-root", required=True)
    parser.add_argument("--libero-config-root", required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=1701)
    parser.add_argument("--minimum-delta-select", type=float, default=0.0)
    parser.add_argument(
        "--require-aggregate-ci-lower-positive",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path, expected in (
        (args.eligibility_plan, args.expected_eligibility_plan_sha256),
        (args.eligibility_status, args.expected_eligibility_status_sha256),
        (args.eligibility_summary, args.expected_eligibility_summary_sha256),
    ):
        actual = sha256_file(path.resolve(strict=True))
        if actual != expected:
            raise RuntimeError(f"digest mismatch for {path}: {actual}")
    plan = _load(args.eligibility_plan)
    status = _load(args.eligibility_status)
    summary = _load(args.eligibility_summary)
    violations = validate_inputs(plan, status, summary) + assert_selection_matches_summary(
        plan, status, summary
    )
    if violations:
        raise ValueError("ineligible screen: " + "; ".join(violations))
    template = build_template(
        plan,
        status,
        summary,
        template_id=args.template_id,
        frozen_at=args.frozen_at,
        eligibility_plan_path=str(args.eligibility_plan),
        eligibility_plan_sha256=args.expected_eligibility_plan_sha256,
        eligibility_status_path=str(args.eligibility_status),
        eligibility_status_sha256=args.expected_eligibility_status_sha256,
        eligibility_summary_path=str(args.eligibility_summary),
        eligibility_summary_sha256=args.expected_eligibility_summary_sha256,
        runtime_output_root=args.runtime_output_root,
        runtime_status_root=args.runtime_status_root,
        libero_config_root=args.libero_config_root,
        bootstrap_seed=args.bootstrap_seed,
        minimum_delta_select=args.minimum_delta_select,
        require_aggregate_ci_lower_positive=args.require_aggregate_ci_lower_positive,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(template, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "template_id": template["template_id"],
                "units": len(template["units"]),
                "units_per_shift": {
                    shift["shift_id"]: sum(
                        unit["shift_id"] == shift["shift_id"]
                        for unit in template["units"]
                    )
                    for shift in plan["shifts"]
                },
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
