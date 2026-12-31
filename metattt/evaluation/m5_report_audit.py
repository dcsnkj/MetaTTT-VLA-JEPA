"""Cross-report contract audit for paired M5 LIBERO conditions.

The real runner writes one JSON report per condition.  This module verifies
that a collection is genuinely paired before any outcome comparison is made:
the experiment lock, trigger, retrieval, pre-adaptation actions, video split,
and update budget must agree, while the condition-specific token rules must
remain distinct and correctly labelled.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence


M5_PAIRED_CONDITIONS = (
    "no_ttt",
    "correct_phase",
    "full_video",
    "wrong_phase",
    "same_count_random",
)


@dataclass(frozen=True, slots=True)
class M5PairedConditionResult:
    condition: str
    success: bool
    policy_steps: int
    committed: bool
    rolled_back: bool
    reference_token_mass: tuple[float, ...]
    actual_token_mass: tuple[float, ...]
    phase_improvement: float | None
    action_drift: float | None
    adaptation_seconds: float | None


@dataclass(frozen=True, slots=True)
class M5PairedReportAudit:
    passed: bool
    lock_id: str | None
    trigger_policy_step: int | None
    conditions: tuple[M5PairedConditionResult, ...]
    violations: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "lock_id": self.lock_id,
            "trigger_policy_step": self.trigger_policy_step,
            "conditions": [asdict(item) for item in self.conditions],
            "violations": list(self.violations),
        }


def _float_tuple(values: Any) -> tuple[float, ...]:
    if not isinstance(values, list):
        return ()
    result = tuple(float(value) for value in values)
    if any(not math.isfinite(value) or value < 0 for value in result):
        return ()
    return result


def _same_mass(left: tuple[float, ...], right: tuple[float, ...]) -> bool:
    return len(left) == len(right) and all(
        math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)
        for a, b in zip(left, right, strict=True)
    )


def _policy_prefix(report: Mapping[str, Any], trigger_step: int) -> list[dict[str, Any]]:
    prefix = []
    for record in report.get("trace", []):
        if record.get("kind") != "policy":
            continue
        step = record.get("policy_step")
        if isinstance(step, int) and step <= trigger_step:
            prefix.append(
                {
                    "policy_step": step,
                    "normalized_action": record.get("normalized_action"),
                    "unnormalized_action": record.get("unnormalized_action"),
                    "simulator_action": record.get("simulator_action"),
                    "policy_simulator_action": record.get("policy_simulator_action"),
                    "contact_perturbation": record.get("contact_perturbation"),
                    "inference_step": record.get("inference_step"),
                    "inference_seed": record.get("inference_seed"),
                    "chunk_offset": record.get("chunk_offset"),
                }
            )
    return prefix


def _policy_record(report: Mapping[str, Any], policy_step: int) -> Mapping[str, Any] | None:
    for record in report.get("trace", []):
        if record.get("kind") == "policy" and record.get("policy_step") == policy_step:
            return record
    return None


def _condition_result(condition: str, report: Mapping[str, Any]) -> M5PairedConditionResult:
    condition_data = (report.get("condition_plan") or {}).get("condition_data") or {}
    adaptation = report.get("adaptation")
    transaction = (adaptation or {}).get("transaction") or {}
    validation = transaction.get("validation") or {}
    outcome = report.get("outcome") or {}
    return M5PairedConditionResult(
        condition=condition,
        success=bool(outcome.get("success", False)),
        policy_steps=int(outcome.get("policy_steps", 0)),
        committed=bool(transaction.get("committed", False)),
        rolled_back=bool(transaction.get("rolled_back", False)),
        reference_token_mass=_float_tuple(condition_data.get("reference_train_token_mass")),
        actual_token_mass=_float_tuple(condition_data.get("actual_train_token_mass")),
        phase_improvement=(
            None
            if "phase_improvement" not in validation
            else float(validation["phase_improvement"])
        ),
        action_drift=(
            None if "action_drift" not in validation else float(validation["action_drift"])
        ),
        adaptation_seconds=(
            None
            if adaptation is None or "seconds" not in adaptation
            else float(adaptation["seconds"])
        ),
    )


def audit_m5_paired_reports(
    reports: Sequence[Mapping[str, Any]],
) -> M5PairedReportAudit:
    """Audit one report for every registered M5 condition.

    Violations are accumulated rather than raised so a failed experiment can
    still produce a useful machine-readable diagnosis.  Callers should require
    ``passed`` before computing or publishing paired comparisons.
    """

    violations: list[str] = []
    by_condition: dict[str, Mapping[str, Any]] = {}
    for report in reports:
        condition = report.get("condition")
        if condition not in M5_PAIRED_CONDITIONS:
            violations.append(f"unknown or missing condition: {condition!r}")
            continue
        if condition in by_condition:
            violations.append(f"duplicate condition report: {condition}")
            continue
        by_condition[condition] = report

    missing = [name for name in M5_PAIRED_CONDITIONS if name not in by_condition]
    if missing:
        violations.append(f"missing condition reports: {missing}")

    ordered = [name for name in M5_PAIRED_CONDITIONS if name in by_condition]
    results = tuple(_condition_result(name, by_condition[name]) for name in ordered)
    if not ordered:
        return M5PairedReportAudit(False, None, None, results, tuple(violations))

    reference_report = by_condition.get("correct_phase", by_condition[ordered[0]])
    reference_plan = reference_report.get("condition_plan") or {}
    reference_lock = reference_plan.get("experiment_lock") or {}
    lock_id = reference_lock.get("lock_id")
    trigger_step = (reference_report.get("trigger") or {}).get("policy_step")
    if not isinstance(lock_id, str) or not lock_id:
        violations.append("correct-phase report has no experiment lock id")
        lock_id = None
    if not isinstance(trigger_step, int) or trigger_step < 0:
        violations.append("correct-phase report has no valid trigger policy step")
        trigger_step = None

    reference_retrieval = reference_plan.get("retrieval_results")
    reference_lock_payload = dict(reference_lock)
    reference_lock_payload.pop("lock_id", None)
    reference_prefix = (
        [] if trigger_step is None else _policy_prefix(reference_report, trigger_step)
    )

    for condition in ordered:
        report = by_condition[condition]
        if report.get("run_kind") != "real_libero_condition_locked_metattt_smoke":
            violations.append(f"{condition}: unexpected run_kind")
        trigger = report.get("trigger") or {}
        if trigger.get("triggered") is not True:
            violations.append(f"{condition}: expected diagnosis was not triggered")
        if trigger_step is not None and trigger.get("policy_step") != trigger_step:
            violations.append(f"{condition}: trigger step differs from correct_phase")
        plan = report.get("condition_plan") or {}
        lock = plan.get("experiment_lock") or {}
        if lock_id is not None and lock.get("lock_id") != lock_id:
            violations.append(f"{condition}: experiment lock id differs")
        lock_payload = dict(lock)
        lock_payload.pop("lock_id", None)
        if lock_payload != reference_lock_payload:
            violations.append(f"{condition}: experiment lock payload differs")
        reference_bank = reference_report.get("phase_bank") or {}
        bank = report.get("phase_bank") or {}
        # Registered artifact digests remain checked by the study validator.
        # Here check the newly explicit runtime protocol without masking its diagnostics.
        for field in (
            "decode_size", "num_frames", "tubelet_size", "pre_context_frames",
            "post_context_frames", "adaptation_view_protocol", "phase_video_config_sha256",
            "source_selection",
        ):
            if bank.get(field) != reference_bank.get(field):
                violations.append(f"{condition}: phase-bank {field} differs from correct_phase")
        if plan.get("source_selection_mode") != reference_plan.get("source_selection_mode"):
            violations.append(f"{condition}: source selection mode differs")
        if plan.get("retrieval_results") != reference_retrieval:
            violations.append(f"{condition}: ranked retrieval results differ")
        if trigger_step is not None and _policy_prefix(report, trigger_step) != reference_prefix:
            violations.append(f"{condition}: pre-adaptation action prefix differs")
        locked_perturbation_mode = lock.get("contact_perturbation_mode")
        if locked_perturbation_mode is not None:
            runtime_perturbation = (report.get("runtime") or {}).get(
                "contact_perturbation"
            ) or {}
            if runtime_perturbation.get("mode") != locked_perturbation_mode:
                violations.append(
                    f"{condition}: runtime contact perturbation mode differs from lock"
                )
            if runtime_perturbation.get("configured_steps") != lock.get(
                "contact_perturbation_steps"
            ):
                violations.append(
                    f"{condition}: runtime contact perturbation steps differ from lock"
                )

    if "correct_phase" in by_condition:
        correct_data = reference_plan.get("condition_data") or {}
        reference_mass = _float_tuple(correct_data.get("reference_train_token_mass"))
        correct_mass = _float_tuple(correct_data.get("actual_train_token_mass"))
        if correct_data.get("token_budget_protocol") != "phase_selected_reference":
            violations.append("correct_phase: wrong token budget protocol")
        if not reference_mass or not _same_mass(reference_mass, correct_mass):
            violations.append("correct_phase: actual token mass differs from its reference")
        train_ids = correct_data.get("train_video_ids")
        validation_ids = correct_data.get("validation_video_ids")
        if not train_ids or not validation_ids or set(train_ids) & set(validation_ids):
            violations.append("correct_phase: train/validation video split is empty or overlapping")

        for condition in ("full_video", "wrong_phase", "same_count_random"):
            if condition not in by_condition:
                continue
            data = (by_condition[condition].get("condition_plan") or {}).get(
                "condition_data"
            ) or {}
            if data.get("train_video_ids") != train_ids:
                violations.append(f"{condition}: training videos differ from correct_phase")
            if data.get("validation_video_ids") != validation_ids:
                violations.append(f"{condition}: validation videos differ from correct_phase")
            if _float_tuple(data.get("validation_token_mass")) != _float_tuple(
                correct_data.get("validation_token_mass")
            ):
                violations.append(f"{condition}: held-out validation token mass differs")

        if "full_video" in by_condition:
            data = (by_condition["full_video"].get("condition_plan") or {}).get(
                "condition_data"
            ) or {}
            full_mass = _float_tuple(data.get("actual_train_token_mass"))
            if data.get("token_budget_protocol") != "fixed_video_explicit":
                violations.append("full_video: must be labelled fixed_video_explicit")
            if len(full_mass) != len(reference_mass) or any(
                actual < reference
                for actual, reference in zip(full_mass, reference_mass, strict=True)
            ):
                violations.append("full_video: token mass is smaller than phase reference")

        for condition in ("wrong_phase", "same_count_random"):
            if condition not in by_condition:
                continue
            data = (by_condition[condition].get("condition_plan") or {}).get(
                "condition_data"
            ) or {}
            actual_mass = _float_tuple(data.get("actual_train_token_mass"))
            if data.get("token_budget_protocol") != "matched_phase_token_mass":
                violations.append(f"{condition}: wrong matched-token protocol")
            if not _same_mass(actual_mass, reference_mass):
                violations.append(f"{condition}: token mass is not matched per video")
            if condition == "same_count_random":
                overlap_mass = _float_tuple(data.get("reference_overlap_mass"))
                if not overlap_mass:
                    violations.append(
                        "same_count_random: reference overlap mass is missing"
                    )
                elif _same_mass(overlap_mass, reference_mass):
                    violations.append(
                        "same_count_random: random mask is identical to correct-phase mask"
                    )

    for condition in ordered:
        report = by_condition[condition]
        adaptation = report.get("adaptation")
        runtime = report.get("runtime") or {}
        if condition == "no_ttt":
            if adaptation is not None or runtime.get("trainable_parameter_count") != 0:
                violations.append("no_ttt: adaptation or trainable parameters were present")
            continue
        transaction = (adaptation or {}).get("transaction") or {}
        committed = transaction.get("committed") is True
        rolled_back = transaction.get("rolled_back") is True
        if committed == rolled_back:
            violations.append(f"{condition}: transaction must commit xor rollback")
        discarded = runtime.get("action_chunk_discarded_after_commit") is True
        if committed and not discarded:
            violations.append(f"{condition}: committed update kept a stale action chunk")
        if rolled_back and discarded:
            violations.append(f"{condition}: rolled-back update discarded an unchanged chunk")
        if trigger_step is not None:
            later = _policy_record(report, trigger_step + 1)
            if later is None:
                violations.append(f"{condition}: no post-adaptation rollout step")
            elif committed and not (
                later.get("inference_step") is True and later.get("chunk_offset") == 0
            ):
                violations.append(
                    f"{condition}: first post-commit step did not generate a fresh chunk"
                )

    return M5PairedReportAudit(
        passed=not violations,
        lock_id=lock_id,
        trigger_policy_step=trigger_step,
        conditions=results,
        violations=tuple(violations),
    )
