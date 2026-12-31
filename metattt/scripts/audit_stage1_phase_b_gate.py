"""Audit the exploratory trigger-to-update gate before a new Stage 1 study."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


CONDITIONS = ("no_ttt", "correct_phase")
PREFIX_FIELDS = (
    "policy_step",
    "normalized_action",
    "unnormalized_action",
    "policy_simulator_action",
    "simulator_action",
    "phase",
    "phase_confidence",
    "should_adapt",
    "target_contact",
    "stable_grasp",
    "object_speed",
    "eef_object_distance",
    "inference_step",
    "inference_seed",
    "chunk_offset",
    "contact_perturbation",
    "visual_shift",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_plan(plan: Mapping[str, Any]) -> tuple[str, ...]:
    violations: list[str] = []
    if plan.get("schema_version") != 1:
        violations.append("schema_version must be 1")
    if plan.get("exploratory") is not True or plan.get("paper_statistics_eligible") is not False:
        violations.append("gate must be exploratory and paper-ineligible")
    if tuple((plan.get("adaptation") or {}).get("conditions", ())) != CONDITIONS:
        violations.append("conditions must be no_ttt and correct_phase")
    if (plan.get("adaptation") or {}).get("selection_protocol") != "deterministic_runtime_retrieval_with_cross_condition_lock_equality":
        violations.append("selection protocol must require paired lock equality")
    if (plan.get("adaptation") or {}).get("update_steps") != 3:
        violations.append("update_steps must be 3")
    shift = plan.get("shift") or {}
    if shift.get("contact_perturbation") != "hold_open_after_contact_and_stable_grasp":
        violations.append("stable-grasp-gated perturbation is required")
    if shift.get("contact_perturbation_steps") != 20:
        violations.append("calibrated perturbation must use 20 steps")
    if shift.get("expected_phase") != "manipulate":
        violations.append("expected phase must be manipulate")
    if shift.get("expected_failure_type") != "object_control_failure":
        violations.append("expected failure type must be object_control_failure")
    if shift.get("max_policy_steps") != 120:
        violations.append("evaluation horizon must be 120 policy steps")
    if set((plan.get("reports") or {})) != set(CONDITIONS):
        violations.append("reports must cover exactly the paired conditions")
    provenance = plan.get("provenance")
    if not isinstance(provenance, list) or len(provenance) < 3:
        violations.append("at least three provenance bindings are required")
    return tuple(violations)


def _positive(values: Any) -> bool:
    return isinstance(values, list) and bool(values) and all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
        for value in values
    )


def _prefix(report: Mapping[str, Any], trigger_step: int) -> list[dict[str, Any]]:
    return [
        {field: record.get(field) for field in PREFIX_FIELDS}
        for record in report.get("trace", [])
        if record.get("kind") == "policy"
        and isinstance(record.get("policy_step"), int)
        and record["policy_step"] <= trigger_step
    ]


def audit_reports(
    plan: Mapping[str, Any], reports: Mapping[str, Mapping[str, Any]]
) -> tuple[str, ...]:
    violations: list[str] = []
    if set(reports) != set(CONDITIONS):
        return ("report set differs from the paired conditions",)
    environment = plan["environment"]
    shift = plan["shift"]
    adaptation_plan = plan["adaptation"]
    locks: dict[str, Any] = {}
    retrievals: dict[str, Any] = {}
    triggers: dict[str, int] = {}
    for condition in CONDITIONS:
        report = reports[condition]
        prefix = f"{condition}: "
        if report.get("project_revision") != plan["expected_project_revision"]:
            violations.append(prefix + "project revision differs from plan")
        if report.get("condition") != condition:
            violations.append(prefix + "condition identity differs from plan")
        actual_environment = report.get("environment") or {}
        for key in ("suite", "task_id", "init_state_id", "seed"):
            if actual_environment.get(key) != environment[key]:
                violations.append(prefix + f"environment.{key} differs from plan")
        trigger = report.get("trigger") or {}
        trigger_step = trigger.get("policy_step")
        if trigger.get("triggered") is not True or not isinstance(trigger_step, int):
            violations.append(prefix + "expected diagnosis did not trigger")
        else:
            triggers[condition] = trigger_step
        if trigger.get("required_expected_phase") != shift["expected_phase"]:
            violations.append(prefix + "expected phase differs from plan")
        accepted = [
            row for row in trigger.get("candidates", [])
            if row.get("accepted_by_experiment") is True
        ]
        if len(accepted) != 1:
            violations.append(prefix + "expected exactly one accepted diagnosis")
        elif (
            accepted[0].get("phase_name") != shift["expected_phase"]
            or accepted[0].get("failure_type") != shift["expected_failure_type"]
            or accepted[0].get("policy_step") != trigger_step
        ):
            violations.append(prefix + "accepted diagnosis differs from frozen trigger")
        runtime = report.get("runtime") or {}
        perturbation = runtime.get("contact_perturbation") or {}
        if perturbation.get("mode") != shift["contact_perturbation"]:
            violations.append(prefix + "perturbation mode differs from plan")
        applied = perturbation.get("applied_policy_steps")
        if (
            perturbation.get("configured_steps") != shift["contact_perturbation_steps"]
            or not isinstance(applied, list)
            or len(applied) != shift["contact_perturbation_steps"]
        ):
            violations.append(prefix + "perturbation was not applied exactly")
        if (report.get("outcome") or {}).get("policy_steps", 0) > shift["max_policy_steps"]:
            violations.append(prefix + "policy horizon exceeded")
        condition_plan = report.get("condition_plan") or {}
        lock = condition_plan.get("experiment_lock") or {}
        locks[condition] = lock
        retrievals[condition] = condition_plan.get("retrieval_results")
        if lock.get("contact_perturbation_mode") != shift["contact_perturbation"]:
            violations.append(prefix + "experiment lock has wrong perturbation mode")
        if lock.get("contact_perturbation_steps") != shift["contact_perturbation_steps"]:
            violations.append(prefix + "experiment lock has wrong perturbation strength")
        if lock.get("diagnosed_phase") != shift["expected_phase"]:
            violations.append(prefix + "experiment lock has wrong diagnosed phase")
        if lock.get("update_steps") != adaptation_plan["update_steps"]:
            violations.append(prefix + "experiment lock has wrong update budget")
        data = condition_plan.get("condition_data") or {}
        if condition == "no_ttt":
            if report.get("adaptation") is not None:
                violations.append(prefix + "No-TTT unexpectedly adapted")
            if runtime.get("trainable_parameter_count") != 0:
                violations.append(prefix + "No-TTT exposed trainable parameters")
            if data.get("adapts") is not False:
                violations.append(prefix + "No-TTT plan is marked adapting")
        else:
            if data.get("adapts") is not True:
                violations.append(prefix + "adapting plan is marked non-adapting")
            if not data.get("train_video_ids") or not data.get("validation_video_ids"):
                violations.append(prefix + "selected train/validation experience is empty")
            if set(data.get("train_video_ids", [])) & set(data.get("validation_video_ids", [])):
                violations.append(prefix + "train/validation videos overlap")
            if not _positive(data.get("actual_train_token_mass")):
                violations.append(prefix + "training token mass is empty or non-positive")
            if not _positive(data.get("validation_token_mass")):
                violations.append(prefix + "validation token mass is empty or non-positive")
            if not isinstance(runtime.get("trainable_parameter_count"), int) or runtime.get("trainable_parameter_count", 0) <= 0:
                violations.append(prefix + "LoRA trainable parameter count is not positive")
            transaction = ((report.get("adaptation") or {}).get("transaction") or {})
            steps = (transaction.get("step_summary") or {}).get("steps")
            if not isinstance(steps, list) or len(steps) != adaptation_plan["update_steps"]:
                violations.append(prefix + "adaptation did not execute three optimizer steps")
            elif any(
                not all(math.isfinite(float(step.get(key, float("nan")))) for key in ("task_loss", "total_loss", "gradient_norm"))
                for step in steps
            ):
                violations.append(prefix + "optimizer metrics contain non-finite values")
            committed = transaction.get("committed") is True
            rolled_back = transaction.get("rolled_back") is True
            if committed == rolled_back:
                violations.append(prefix + "transaction must commit xor rollback")
            if (runtime.get("action_chunk_discarded_after_commit") is True) != committed:
                violations.append(prefix + "action chunk handling differs from transaction")

    if len(triggers) == 2:
        reference_step = triggers["no_ttt"]
        if triggers["correct_phase"] != reference_step:
            violations.append("paired trigger steps differ")
        elif _prefix(reports["no_ttt"], reference_step) != _prefix(
            reports["correct_phase"], reference_step
        ):
            violations.append("paired pre-adaptation rollout prefixes differ")
    if locks.get("no_ttt") != locks.get("correct_phase"):
        violations.append("paired experiment locks differ")
    if retrievals.get("no_ttt") != retrievals.get("correct_phase"):
        violations.append("paired retrieval results differ")
    return tuple(violations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite gate summary: {args.output}")
    if sha256_file(args.plan) != args.expected_plan_sha256:
        raise RuntimeError("Phase B plan SHA-256 mismatch")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    violations = list(validate_plan(plan))
    for binding in plan.get("provenance", []):
        path = Path(binding["path"]).resolve(strict=True)
        if sha256_file(path) != binding["sha256"]:
            violations.append(f"provenance digest mismatch: {path}")
    reports: dict[str, dict[str, Any]] = {}
    for condition, path_text in plan.get("reports", {}).items():
        path = (args.plan.parents[1] / path_text).resolve(strict=True)
        reports[condition] = json.loads(path.read_text(encoding="utf-8"))
    violations.extend(audit_reports(plan, reports))
    adapting = reports.get("correct_phase", {})
    condition_data = (adapting.get("condition_plan") or {}).get("condition_data") or {}
    transaction = ((adapting.get("adaptation") or {}).get("transaction") or {})
    summary = {
        "study_id": plan.get("study_id"),
        "plan_sha256": args.expected_plan_sha256,
        "project_revision": plan.get("expected_project_revision"),
        "paper_statistics_eligible": False,
        "passed": not violations,
        "violations": violations,
        "trigger_policy_step": (adapting.get("trigger") or {}).get("policy_step"),
        "train_video_ids": condition_data.get("train_video_ids", []),
        "validation_video_ids": condition_data.get("validation_video_ids", []),
        "train_token_mass": condition_data.get("actual_train_token_mass", []),
        "validation_token_mass": condition_data.get("validation_token_mass", []),
        "trainable_parameter_count": (adapting.get("runtime") or {}).get("trainable_parameter_count"),
        "optimizer_steps": len((transaction.get("step_summary") or {}).get("steps") or []),
        "committed": transaction.get("committed"),
        "rolled_back": transaction.get("rolled_back"),
        "no_ttt_optimizer_steps": 0 if reports.get("no_ttt", {}).get("adaptation") is None else None,
        "report_sha256": {
            condition: sha256_file((args.plan.parents[1] / path).resolve(strict=True))
            for condition, path in plan["reports"].items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(summary, indent=2))
    if violations:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
