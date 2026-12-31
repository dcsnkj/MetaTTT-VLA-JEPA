"""Study-level eligibility gates and summaries for paired M5 experiments.

This module deliberately sits above :mod:`m5_report_audit`.  A five-condition
unit must first pass the within-unit contract audit; only independently selected,
preregistered units may then contribute to aggregate success-rate statistics.
Engineering probes remain useful evidence, but are rejected from paper metrics.
Preregistered controlled shifts are represented separately from natural failures
and are accepted only when every report proves the frozen intervention exactly.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from metattt.evaluation.m5_report_audit import (
    M5_PAIRED_CONDITIONS,
    M5PairedConditionResult,
    audit_m5_paired_reports,
)


M5_MIN_PAPER_UNITS = 10
M5_MIN_DISTINCT_TASKS = 2
M5_MIN_DISTINCT_ACTION_SEEDS = 2
M5_ELIGIBLE_SELECTION_PROVENANCE = "preregistered_outcome_blind"
M5_STUDY_NATURAL_FAILURE = "natural_failure"
M5_STUDY_PREREGISTERED_CONTROLLED_SHIFT = "preregistered_controlled_shift"
M5_STUDY_TYPES = (
    M5_STUDY_NATURAL_FAILURE,
    M5_STUDY_PREREGISTERED_CONTROLLED_SHIFT,
)
M5_SHIFT_CLASSES = (
    "natural",
    "camera_viewpoint",
    "appearance",
    "object_geometry",
    "distractors",
    "task_recomposition",
    "dynamics_contact_friction",
    "embodiment",
)
M5_CONTROLLED_SHIFT_MODES = (
    "hold_closed_after_contact",
    "hold_open_after_contact",
)
M5_CONTROLLED_SHIFT_ACTIVATION = "once_after_first_observed_real_target_contact"
M5_PREREGISTERED_LOCK_FIELDS = (
    "checkpoint_id",
    "suite",
    "task_id",
    "init_state_id",
    "action_seed",
    "max_policy_steps",
    "num_wait_steps",
    "action_chunk_size",
    "diagnosed_phase",
    "wrong_phase_name",
    "wrong_phase_span_index",
    "num_frames",
    "tubelet_size",
    "update_steps",
    "learning_rate",
    "random_token_seed",
    "contact_perturbation_mode",
    "contact_perturbation_steps",
    "split_protocol",
)
M5_PREREGISTERED_RETRIEVAL_FIELDS = (
    "retrieval_top_k",
    "validation_video_count",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_m5_unit_registration_sha256(unit: Mapping[str, Any]) -> str:
    """Hash immutable unit registration fields, excluding result locations."""

    payload = {
        key: value
        for key, value in unit.items()
        if key not in {"registration_sha256", "reports"}
    }
    return _canonical_sha256(payload)


def compute_m5_study_registration_sha256(manifest: Mapping[str, Any]) -> str:
    """Hash the frozen study design while allowing reports to be attached later."""

    payload = {
        key: value
        for key, value in manifest.items()
        if key != "registration_sha256"
    }
    units = payload.get("units")
    if isinstance(units, list):
        payload["units"] = [
            (
                {
                    key: value
                    for key, value in unit.items()
                    if key != "reports"
                }
                if isinstance(unit, Mapping)
                else unit
            )
            for unit in units
        ]
    return _canonical_sha256(payload)


@dataclass(frozen=True, slots=True)
class M5StudyUnitAudit:
    unit_id: str
    suite: str | None
    task_id: int | None
    init_state_id: int | None
    action_seed: int | None
    lock_id: str | None
    passed: bool
    violations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class M5StudyConditionSummary:
    condition: str
    unit_count: int
    successes: int
    success_rate: float
    success_rate_ci95: tuple[float, float]
    rescue_count_vs_no_ttt: int
    negative_transfer_count_vs_no_ttt: int
    total_policy_steps: int
    mean_policy_steps: float
    inference_calls: int
    total_inference_seconds: float
    mean_inference_seconds_per_unit: float
    total_adaptation_seconds: float
    mean_adaptation_seconds_per_unit: float
    total_rollout_and_adaptation_seconds: float
    mean_rollout_and_adaptation_seconds: float
    commits: int
    rollbacks: int
    commit_rate: float | None
    rollback_rate: float | None
    mean_phase_improvement: float | None
    mean_action_drift: float | None
    adaptation_token_mass: float
    gradient_steps: int
    successes_per_1000_adaptation_tokens: float | None


@dataclass(frozen=True, slots=True)
class M5StudyPairedComparison:
    left_condition: str
    right_condition: str
    unit_count: int
    success_rate_difference: float
    left_only_successes: int
    right_only_successes: int
    tied_outcomes: int
    mean_policy_steps_difference: float


@dataclass(frozen=True, slots=True)
class M5StudySummary:
    passed: bool
    paper_statistics_eligible: bool
    study_id: str | None
    study_type: str | None
    shift_class: str | None
    unit_count: int
    distinct_task_count: int
    distinct_action_seed_count: int
    unit_audits: tuple[M5StudyUnitAudit, ...]
    conditions: tuple[M5StudyConditionSummary, ...]
    paired_comparisons: tuple[M5StudyPairedComparison, ...]
    violations: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "paper_statistics_eligible": self.paper_statistics_eligible,
            "study_id": self.study_id,
            "study_type": self.study_type,
            "shift_class": self.shift_class,
            "unit_count": self.unit_count,
            "distinct_task_count": self.distinct_task_count,
            "distinct_action_seed_count": self.distinct_action_seed_count,
            "unit_audits": [asdict(item) for item in self.unit_audits],
            "conditions": [asdict(item) for item in self.conditions],
            "paired_comparisons": [asdict(item) for item in self.paired_comparisons],
            "violations": list(self.violations),
        }


@dataclass(frozen=True, slots=True)
class _UnitOutcome:
    result: M5PairedConditionResult
    inference_calls: int
    inference_seconds: float
    rollout_and_adaptation_seconds: float
    adaptation_token_mass: float
    gradient_steps: int


def _mean(values: Sequence[float | int]) -> float:
    return float(sum(values) / len(values))


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """Return the two-sided 95% Wilson score interval for a binomial rate."""

    if total <= 0:
        raise ValueError("Wilson interval requires at least one observation")
    z = 1.959963984540054
    probability = successes / total
    denominator = 1.0 + z * z / total
    centre = (probability + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            probability * (1.0 - probability) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, centre - radius), min(1.0, centre + radius)


def _valid_number(value: Any, *, minimum: float = 0.0) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= minimum
    )


def _unit_identity(unit: Mapping[str, Any]) -> tuple[Any, Any, Any, Any]:
    return (
        unit.get("suite"),
        unit.get("task_id"),
        unit.get("init_state_id"),
        unit.get("action_seed"),
    )


def _controlled_shift_violations(
    controlled_shift: Any,
) -> list[str]:
    prefix = "manifest: controlled_shift"
    if not isinstance(controlled_shift, Mapping):
        return [f"{prefix} metadata is required for preregistered_controlled_shift"]

    violations: list[str] = []
    shift_id = controlled_shift.get("shift_id")
    if not isinstance(shift_id, str) or not shift_id.strip():
        violations.append(f"{prefix}.shift_id must be a non-empty string")
    if controlled_shift.get("intervention") != "contact_action_perturbation":
        violations.append(
            f"{prefix}.intervention must be 'contact_action_perturbation'"
        )
    if controlled_shift.get("mode") not in M5_CONTROLLED_SHIFT_MODES:
        violations.append(
            f"{prefix}.mode must be one of {M5_CONTROLLED_SHIFT_MODES}"
        )
    steps = controlled_shift.get("steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        violations.append(f"{prefix}.steps must be a positive integer")
    if controlled_shift.get("activation") != M5_CONTROLLED_SHIFT_ACTIVATION:
        violations.append(
            f"{prefix}.activation must be {M5_CONTROLLED_SHIFT_ACTIVATION!r}"
        )
    action = controlled_shift.get("simulator_action")
    if (
        not isinstance(action, list)
        or len(action) != 7
        or any(not _valid_number(value, minimum=-math.inf) for value in action)
    ):
        violations.append(
            f"{prefix}.simulator_action must contain seven finite numeric values"
        )
    if controlled_shift.get("applied_to_all_conditions") is not True:
        violations.append(f"{prefix}.applied_to_all_conditions must be true")
    return violations


def _manifest_gate_violations(manifest: Mapping[str, Any]) -> list[str]:
    violations: list[str] = []
    if manifest.get("schema_version") != 2:
        violations.append("manifest: schema_version must be 2")
    if not isinstance(manifest.get("study_id"), str) or not manifest["study_id"].strip():
        violations.append("manifest: study_id must be a non-empty string")
    registration_sha = manifest.get("registration_sha256")
    if not isinstance(registration_sha, str) or _SHA256_RE.fullmatch(registration_sha) is None:
        violations.append("manifest: registration_sha256 must be lowercase SHA-256")
    else:
        try:
            computed_sha = compute_m5_study_registration_sha256(manifest)
        except (TypeError, ValueError, OverflowError) as error:
            violations.append(f"manifest: registration payload is not canonical JSON: {error!r}")
        else:
            if registration_sha != computed_sha:
                violations.append("manifest: registration_sha256 does not match frozen content")
    if manifest.get("paper_statistics_eligible") is not True:
        violations.append("manifest: paper_statistics_eligible must be true")
    if manifest.get("selection_provenance") != M5_ELIGIBLE_SELECTION_PROVENANCE:
        violations.append(
            "manifest: selection_provenance must be "
            f"{M5_ELIGIBLE_SELECTION_PROVENANCE!r}"
        )
    if manifest.get("post_selected") is not False:
        violations.append("manifest: post_selected must be false")
    if manifest.get("controlled_probe") is not False:
        violations.append("manifest: controlled_probe must be false")

    study_type = manifest.get("study_type")
    shift_class = manifest.get("shift_class")
    if study_type not in M5_STUDY_TYPES:
        violations.append(f"manifest: study_type must be one of {M5_STUDY_TYPES}")
    if shift_class not in M5_SHIFT_CLASSES:
        violations.append(f"manifest: shift_class must be one of {M5_SHIFT_CLASSES}")
    if study_type == M5_STUDY_NATURAL_FAILURE:
        if shift_class != "natural":
            violations.append("manifest: natural_failure requires shift_class='natural'")
        if manifest.get("controlled_shift") is not None:
            violations.append("manifest: natural_failure must not declare controlled_shift")
    elif study_type == M5_STUDY_PREREGISTERED_CONTROLLED_SHIFT:
        if shift_class == "natural":
            violations.append(
                "manifest: preregistered_controlled_shift requires a non-natural shift_class"
            )
        violations.extend(_controlled_shift_violations(manifest.get("controlled_shift")))

    phase_bank = manifest.get("phase_bank")
    if not isinstance(phase_bank, Mapping):
        violations.append("manifest: phase_bank metadata is required")
    else:
        if phase_bank.get("independently_labeled") is not True:
            violations.append("manifest: phase bank must be independently labeled")
        digest = phase_bank.get("manifest_sha256")
        if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
            violations.append("manifest: phase_bank.manifest_sha256 must be lowercase SHA-256")
        attestation_digest = phase_bank.get("annotation_attestation_sha256")
        if (
            not isinstance(attestation_digest, str)
            or _SHA256_RE.fullmatch(attestation_digest) is None
        ):
            violations.append(
                "manifest: phase_bank.annotation_attestation_sha256 must be lowercase SHA-256"
            )
        embeddings_digest = phase_bank.get("embeddings_sha256")
        if (
            not isinstance(embeddings_digest, str)
            or _SHA256_RE.fullmatch(embeddings_digest) is None
        ):
            violations.append(
                "manifest: phase_bank.embeddings_sha256 must be lowercase SHA-256"
            )

    revision = manifest.get("expected_project_revision")
    if not isinstance(revision, str) or _GIT_REVISION_RE.fullmatch(revision) is None:
        violations.append("manifest: expected_project_revision must be a full lowercase git SHA")

    minimum_units = manifest.get("minimum_eligible_units")
    if (
        not isinstance(minimum_units, int)
        or isinstance(minimum_units, bool)
        or minimum_units < M5_MIN_PAPER_UNITS
    ):
        violations.append(
            f"manifest: minimum_eligible_units must be at least {M5_MIN_PAPER_UNITS}"
        )
    minimum_tasks = manifest.get("minimum_distinct_tasks")
    if (
        not isinstance(minimum_tasks, int)
        or isinstance(minimum_tasks, bool)
        or minimum_tasks < M5_MIN_DISTINCT_TASKS
    ):
        violations.append(
            f"manifest: minimum_distinct_tasks must be at least {M5_MIN_DISTINCT_TASKS}"
        )
    minimum_seeds = manifest.get("minimum_distinct_action_seeds")
    if (
        not isinstance(minimum_seeds, int)
        or isinstance(minimum_seeds, bool)
        or minimum_seeds < M5_MIN_DISTINCT_ACTION_SEEDS
    ):
        violations.append(
            "manifest: minimum_distinct_action_seeds must be at least "
            f"{M5_MIN_DISTINCT_ACTION_SEEDS}"
        )
    return violations


def _unit_metadata_violations(
    unit_id: str,
    unit: Mapping[str, Any],
    *,
    study_type: Any,
    shift_class: Any,
) -> list[str]:
    violations: list[str] = []
    if unit.get("paper_statistics_eligible") is not True:
        violations.append(f"{unit_id}: paper_statistics_eligible must be true")
    if unit.get("selection_provenance") != M5_ELIGIBLE_SELECTION_PROVENANCE:
        violations.append(
            f"{unit_id}: selection_provenance must be "
            f"{M5_ELIGIBLE_SELECTION_PROVENANCE!r}"
        )
    if unit.get("post_selected") is not False:
        violations.append(f"{unit_id}: post_selected must be false")
    if unit.get("controlled_probe") is not False:
        violations.append(f"{unit_id}: controlled_probe must be false")
    if unit.get("study_type") != study_type:
        violations.append(f"{unit_id}: study_type differs from manifest")
    if unit.get("shift_class") != shift_class:
        violations.append(f"{unit_id}: shift_class differs from manifest")
    if not isinstance(unit.get("registration_id"), str) or not unit["registration_id"].strip():
        violations.append(f"{unit_id}: registration_id must be a non-empty string")
    registration_sha = unit.get("registration_sha256")
    if not isinstance(registration_sha, str) or _SHA256_RE.fullmatch(registration_sha) is None:
        violations.append(f"{unit_id}: registration_sha256 must be lowercase SHA-256")
    else:
        try:
            computed_sha = compute_m5_unit_registration_sha256(unit)
        except (TypeError, ValueError, OverflowError) as error:
            violations.append(
                f"{unit_id}: registration payload is not canonical JSON: {error!r}"
            )
        else:
            if registration_sha != computed_sha:
                violations.append(
                    f"{unit_id}: registration_sha256 does not match frozen content"
                )

    suite, task_id, init_state_id, action_seed = _unit_identity(unit)
    if not isinstance(suite, str) or not suite:
        violations.append(f"{unit_id}: suite must be a non-empty string")
    for name, value in (
        ("task_id", task_id),
        ("init_state_id", init_state_id),
        ("action_seed", action_seed),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            violations.append(f"{unit_id}: {name} must be a non-negative integer")

    expected_lock = unit.get("expected_lock")
    if not isinstance(expected_lock, Mapping):
        violations.append(f"{unit_id}: expected_lock metadata is required")
    else:
        required = set(M5_PREREGISTERED_LOCK_FIELDS) | set(
            M5_PREREGISTERED_RETRIEVAL_FIELDS
        )
        missing = sorted(required - set(expected_lock))
        unknown = sorted(set(expected_lock) - required)
        if missing:
            violations.append(f"{unit_id}: expected_lock fields are missing: {missing}")
        if unknown:
            violations.append(f"{unit_id}: expected_lock has unaudited fields: {unknown}")
        retrieval_top_k = expected_lock.get("retrieval_top_k")
        validation_count = expected_lock.get("validation_video_count")
        if (
            not isinstance(retrieval_top_k, int)
            or isinstance(retrieval_top_k, bool)
            or retrieval_top_k <= 1
        ):
            violations.append(f"{unit_id}: expected_lock.retrieval_top_k must exceed one")
        if (
            not isinstance(validation_count, int)
            or isinstance(validation_count, bool)
            or validation_count <= 0
            or (
                isinstance(retrieval_top_k, int)
                and not isinstance(retrieval_top_k, bool)
                and validation_count >= retrieval_top_k
            )
        ):
            violations.append(
                f"{unit_id}: expected_lock.validation_video_count must be positive "
                "and smaller than retrieval_top_k"
            )
    return violations


def _report_registration_violations(
    unit_id: str,
    condition: str,
    report: Mapping[str, Any],
    *,
    unit: Mapping[str, Any],
    phase_bank: Any,
) -> list[str]:
    prefix = f"{unit_id}/{condition}"
    violations: list[str] = []
    expected_lock = unit.get("expected_lock")
    lock = ((report.get("condition_plan") or {}).get("experiment_lock") or {})
    if isinstance(expected_lock, Mapping):
        for field in M5_PREREGISTERED_LOCK_FIELDS:
            if lock.get(field) != expected_lock.get(field):
                violations.append(
                    f"{prefix}: experiment lock {field} differs from registration"
                )
        train_selections = lock.get("train_selections")
        validation_selections = lock.get("validation_selections")
        if not isinstance(train_selections, list):
            train_selections = []
        if not isinstance(validation_selections, list):
            validation_selections = []
        if (
            len(train_selections) + len(validation_selections)
            != expected_lock.get("retrieval_top_k")
        ):
            violations.append(
                f"{prefix}: locked retrieval count differs from registration"
            )
        if len(validation_selections) != expected_lock.get("validation_video_count"):
            violations.append(
                f"{prefix}: locked validation-video count differs from registration"
            )

    report_phase_bank = report.get("phase_bank")
    if not isinstance(report_phase_bank, Mapping):
        violations.append(f"{prefix}: phase_bank report metadata is required")
    elif isinstance(phase_bank, Mapping):
        for field in (
            "manifest_sha256",
            "annotation_attestation_sha256",
            "embeddings_sha256",
        ):
            expected_value = phase_bank.get(field)
            if expected_value is not None and report_phase_bank.get(field) != expected_value:
                violations.append(
                    f"{prefix}: phase_bank.{field} differs from registration"
                )
    return violations


def _report_study_design_violations(
    unit_id: str,
    condition: str,
    report: Mapping[str, Any],
    *,
    study_type: Any,
    controlled_shift: Any,
) -> list[str]:
    prefix = f"{unit_id}/{condition}"
    lock = ((report.get("condition_plan") or {}).get("experiment_lock") or {})
    runtime = ((report.get("runtime") or {}).get("contact_perturbation") or {})
    lock_mode = lock.get("contact_perturbation_mode")
    lock_steps = lock.get("contact_perturbation_steps")

    if study_type == M5_STUDY_NATURAL_FAILURE:
        violations = []
        if lock_mode != "none" or lock_steps != 0:
            violations.append(
                f"{prefix}: natural_failure report must lock contact perturbation to none/0"
            )
        if runtime.get("mode") != "none" or runtime.get("configured_steps") != 0:
            violations.append(
                f"{prefix}: natural_failure runtime must use contact perturbation none/0"
            )
        return violations

    if study_type != M5_STUDY_PREREGISTERED_CONTROLLED_SHIFT or not isinstance(
        controlled_shift, Mapping
    ):
        return []

    violations: list[str] = []
    expected_mode = controlled_shift.get("mode")
    expected_steps = controlled_shift.get("steps")
    if lock_mode != expected_mode or lock_steps != expected_steps:
        violations.append(
            f"{prefix}: experiment lock contact perturbation differs from controlled_shift"
        )
    if runtime.get("mode") != expected_mode or runtime.get("configured_steps") != expected_steps:
        violations.append(
            f"{prefix}: runtime contact perturbation differs from controlled_shift"
        )

    source_step = runtime.get("source_contact_policy_step")
    applied_steps = runtime.get("applied_policy_steps")
    if not isinstance(source_step, int) or isinstance(source_step, bool) or source_step < 0:
        violations.append(
            f"{prefix}: controlled shift requires a non-negative source contact step"
        )
    expected_applied_steps = (
        list(range(source_step + 1, source_step + 1 + expected_steps))
        if isinstance(source_step, int)
        and not isinstance(source_step, bool)
        and isinstance(expected_steps, int)
        and not isinstance(expected_steps, bool)
        and expected_steps > 0
        else None
    )
    if applied_steps != expected_applied_steps:
        violations.append(
            f"{prefix}: applied contact-perturbation steps differ from controlled_shift"
        )

    trace_by_step = {
        record.get("policy_step"): record
        for record in report.get("trace", [])
        if isinstance(record, Mapping) and record.get("kind") == "policy"
    }
    expected_action = controlled_shift.get("simulator_action")
    if expected_applied_steps is not None:
        for application_index, policy_step in enumerate(expected_applied_steps):
            record = trace_by_step.get(policy_step)
            perturbation = (record or {}).get("contact_perturbation") or {}
            if (
                record is None
                or perturbation.get("applied") is not True
                or perturbation.get("source_contact_policy_step") != source_step
                or perturbation.get("application_index") != application_index
                or record.get("simulator_action") != expected_action
            ):
                violations.append(
                    f"{prefix}: trace does not match controlled_shift at policy step {policy_step}"
                )
    return violations


def _report_metric_violations(
    unit_id: str,
    condition: str,
    report: Mapping[str, Any],
    result: M5PairedConditionResult,
) -> tuple[list[str], _UnitOutcome | None]:
    prefix = f"{unit_id}/{condition}"
    violations: list[str] = []
    outcome = report.get("outcome")
    if not isinstance(outcome, Mapping) or not isinstance(outcome.get("success"), bool):
        violations.append(f"{prefix}: outcome.success must be boolean")
    if result.policy_steps <= 0:
        violations.append(f"{prefix}: outcome.policy_steps must be positive")

    timing = report.get("timing")
    if not isinstance(timing, Mapping):
        violations.append(f"{prefix}: timing is required")
        return violations, None
    inference_values = timing.get("inference_seconds")
    if not isinstance(inference_values, list) or not inference_values:
        violations.append(f"{prefix}: timing.inference_seconds must be non-empty")
        inference_values = []
    elif any(not _valid_number(value) for value in inference_values):
        violations.append(f"{prefix}: timing.inference_seconds contains invalid values")
        inference_values = []
    rollout_seconds = timing.get("rollout_and_adaptation_seconds")
    if not _valid_number(rollout_seconds):
        violations.append(
            f"{prefix}: timing.rollout_and_adaptation_seconds must be finite and non-negative"
        )

    if condition == "no_ttt":
        adaptation_seconds = 0.0
        adaptation_token_mass = 0.0
        gradient_steps = 0
    else:
        if result.phase_improvement is None or not math.isfinite(result.phase_improvement):
            violations.append(f"{prefix}: finite phase_improvement is required")
        if result.action_drift is None or not _valid_number(result.action_drift):
            violations.append(f"{prefix}: finite non-negative action_drift is required")
        if result.adaptation_seconds is None or not _valid_number(result.adaptation_seconds):
            violations.append(f"{prefix}: finite non-negative adaptation seconds are required")
            adaptation_seconds = 0.0
        else:
            adaptation_seconds = result.adaptation_seconds
        adaptation_token_mass = float(sum(result.actual_token_mass))
        if adaptation_token_mass <= 0:
            violations.append(f"{prefix}: adaptation token mass must be positive")
        steps = (
            (((report.get("adaptation") or {}).get("transaction") or {}).get("step_summary") or {})
            .get("steps")
        )
        if not isinstance(steps, list) or not steps:
            violations.append(f"{prefix}: executed gradient steps are missing")
            gradient_steps = 0
        else:
            gradient_steps = len(steps)

    if violations:
        return violations, None
    return [], _UnitOutcome(
        result=result,
        inference_calls=len(inference_values),
        inference_seconds=float(sum(inference_values)),
        rollout_and_adaptation_seconds=float(rollout_seconds),
        adaptation_token_mass=adaptation_token_mass,
        gradient_steps=gradient_steps,
    )


def evaluate_m5_study(
    manifest: Mapping[str, Any],
    reports_by_unit: Mapping[str, Sequence[Mapping[str, Any]]],
) -> M5StudySummary:
    """Validate and summarize an independently selected M5 paired study.

    Any eligibility, identity, contract, timing, or sample-size violation rejects
    the whole study and suppresses aggregate metrics.  This prevents a partial or
    post-selected report set from accidentally becoming a paper result.
    """

    violations = _manifest_gate_violations(manifest)
    raw_units = manifest.get("units")
    if not isinstance(raw_units, list):
        violations.append("manifest: units must be a list")
        raw_units = []

    unit_audits: list[M5StudyUnitAudit] = []
    outcomes: dict[str, dict[str, _UnitOutcome]] = {}
    seen_unit_ids: set[str] = set()
    seen_identities: set[tuple[Any, Any, Any, Any]] = set()
    seen_locks: set[str] = set()
    tasks: set[tuple[str, int]] = set()
    seeds: set[int] = set()
    expected_revision = manifest.get("expected_project_revision")

    for index, raw_unit in enumerate(raw_units):
        if not isinstance(raw_unit, Mapping):
            unit_id = f"unit[{index}]"
            message = f"{unit_id}: unit entry must be an object"
            violations.append(message)
            unit_audits.append(
                M5StudyUnitAudit(unit_id, None, None, None, None, None, False, (message,))
            )
            continue
        raw_unit_id = raw_unit.get("unit_id")
        unit_id = raw_unit_id if isinstance(raw_unit_id, str) and raw_unit_id else f"unit[{index}]"
        unit_violations = _unit_metadata_violations(
            unit_id,
            raw_unit,
            study_type=manifest.get("study_type"),
            shift_class=manifest.get("shift_class"),
        )
        if unit_id in seen_unit_ids:
            unit_violations.append(f"{unit_id}: duplicate unit_id")
        seen_unit_ids.add(unit_id)

        identity = _unit_identity(raw_unit)
        if identity in seen_identities:
            unit_violations.append(f"{unit_id}: duplicate suite/task/init/action-seed unit")
        seen_identities.add(identity)
        suite, task_id, init_state_id, action_seed = identity
        if isinstance(suite, str) and isinstance(task_id, int) and not isinstance(task_id, bool):
            tasks.add((suite, task_id))
        if isinstance(action_seed, int) and not isinstance(action_seed, bool):
            seeds.add(action_seed)

        reports = reports_by_unit.get(unit_id)
        audit = None
        if reports is None:
            unit_violations.append(f"{unit_id}: report set is missing")
        else:
            try:
                audit = audit_m5_paired_reports(reports)
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                unit_violations.append(f"{unit_id}: paired audit raised {error!r}")
            if audit is not None and not audit.passed:
                unit_violations.extend(
                    f"{unit_id}: paired audit: {message}" for message in audit.violations
                )

        lock_id = None if audit is None else audit.lock_id
        if lock_id is not None:
            if lock_id in seen_locks:
                unit_violations.append(f"{unit_id}: duplicate experiment lock across units")
            seen_locks.add(lock_id)

        unit_outcomes: dict[str, _UnitOutcome] = {}
        if audit is not None and audit.passed and reports is not None:
            by_condition = {report.get("condition"): report for report in reports}
            for condition, result in zip(M5_PAIRED_CONDITIONS, audit.conditions, strict=True):
                report = by_condition[condition]
                environment = report.get("environment") or {}
                expected_environment = {
                    "suite": suite,
                    "task_id": task_id,
                    "init_state_id": init_state_id,
                    "seed": action_seed,
                }
                for field, expected_value in expected_environment.items():
                    if environment.get(field) != expected_value:
                        unit_violations.append(
                            f"{unit_id}/{condition}: environment.{field} differs from manifest"
                        )
                if report.get("project_revision") != expected_revision:
                    unit_violations.append(
                        f"{unit_id}/{condition}: project_revision differs from manifest"
                    )
                unit_violations.extend(
                    _report_study_design_violations(
                        unit_id,
                        condition,
                        report,
                        study_type=manifest.get("study_type"),
                        controlled_shift=manifest.get("controlled_shift"),
                    )
                )
                unit_violations.extend(
                    _report_registration_violations(
                        unit_id,
                        condition,
                        report,
                        unit=raw_unit,
                        phase_bank=manifest.get("phase_bank"),
                    )
                )
                metric_violations, unit_outcome = _report_metric_violations(
                    unit_id, condition, report, result
                )
                unit_violations.extend(metric_violations)
                if unit_outcome is not None:
                    unit_outcomes[condition] = unit_outcome

        unit_passed = not unit_violations
        if unit_passed:
            outcomes[unit_id] = unit_outcomes
        violations.extend(unit_violations)
        unit_audits.append(
            M5StudyUnitAudit(
                unit_id=unit_id,
                suite=suite if isinstance(suite, str) else None,
                task_id=task_id if isinstance(task_id, int) and not isinstance(task_id, bool) else None,
                init_state_id=(
                    init_state_id
                    if isinstance(init_state_id, int) and not isinstance(init_state_id, bool)
                    else None
                ),
                action_seed=(
                    action_seed
                    if isinstance(action_seed, int) and not isinstance(action_seed, bool)
                    else None
                ),
                lock_id=lock_id,
                passed=unit_passed,
                violations=tuple(unit_violations),
            )
        )

    unknown_report_units = sorted(set(reports_by_unit) - seen_unit_ids)
    if unknown_report_units:
        violations.append(f"reports supplied for unknown units: {unknown_report_units}")

    minimum_units = manifest.get("minimum_eligible_units")
    if isinstance(minimum_units, int) and not isinstance(minimum_units, bool):
        if len(raw_units) < minimum_units:
            violations.append(
                f"study has {len(raw_units)} units, fewer than required {minimum_units}"
            )
    minimum_tasks = manifest.get("minimum_distinct_tasks")
    if isinstance(minimum_tasks, int) and not isinstance(minimum_tasks, bool):
        if len(tasks) < minimum_tasks:
            violations.append(
                f"study has {len(tasks)} distinct tasks, fewer than required {minimum_tasks}"
            )
    minimum_seeds = manifest.get("minimum_distinct_action_seeds")
    if isinstance(minimum_seeds, int) and not isinstance(minimum_seeds, bool):
        if len(seeds) < minimum_seeds:
            violations.append(
                f"study has {len(seeds)} distinct action seeds, fewer than required {minimum_seeds}"
            )

    passed = not violations
    if not passed:
        return M5StudySummary(
            passed=False,
            paper_statistics_eligible=False,
            study_id=manifest.get("study_id") if isinstance(manifest.get("study_id"), str) else None,
            study_type=(
                manifest.get("study_type")
                if isinstance(manifest.get("study_type"), str)
                else None
            ),
            shift_class=(
                manifest.get("shift_class")
                if isinstance(manifest.get("shift_class"), str)
                else None
            ),
            unit_count=len(raw_units),
            distinct_task_count=len(tasks),
            distinct_action_seed_count=len(seeds),
            unit_audits=tuple(unit_audits),
            conditions=(),
            paired_comparisons=(),
            violations=tuple(violations),
        )

    ordered_units = [str(unit["unit_id"]) for unit in raw_units]
    no_ttt_success = {
        unit_id: outcomes[unit_id]["no_ttt"].result.success for unit_id in ordered_units
    }
    condition_summaries: list[M5StudyConditionSummary] = []
    for condition in M5_PAIRED_CONDITIONS:
        rows = [outcomes[unit_id][condition] for unit_id in ordered_units]
        successes = sum(row.result.success for row in rows)
        adapting = condition != "no_ttt"
        commits = sum(row.result.committed for row in rows) if adapting else 0
        rollbacks = sum(row.result.rolled_back for row in rows) if adapting else 0
        phase_improvements = [
            row.result.phase_improvement
            for row in rows
            if row.result.phase_improvement is not None
        ]
        action_drifts = [
            row.result.action_drift for row in rows if row.result.action_drift is not None
        ]
        token_mass = sum(row.adaptation_token_mass for row in rows)
        condition_summaries.append(
            M5StudyConditionSummary(
                condition=condition,
                unit_count=len(rows),
                successes=successes,
                success_rate=successes / len(rows),
                success_rate_ci95=_wilson_interval(successes, len(rows)),
                rescue_count_vs_no_ttt=sum(
                    row.result.success and not no_ttt_success[unit_id]
                    for unit_id, row in zip(ordered_units, rows, strict=True)
                )
                if adapting
                else 0,
                negative_transfer_count_vs_no_ttt=sum(
                    not row.result.success and no_ttt_success[unit_id]
                    for unit_id, row in zip(ordered_units, rows, strict=True)
                )
                if adapting
                else 0,
                total_policy_steps=sum(row.result.policy_steps for row in rows),
                mean_policy_steps=_mean([row.result.policy_steps for row in rows]),
                inference_calls=sum(row.inference_calls for row in rows),
                total_inference_seconds=sum(row.inference_seconds for row in rows),
                mean_inference_seconds_per_unit=_mean(
                    [row.inference_seconds for row in rows]
                ),
                total_adaptation_seconds=sum(row.result.adaptation_seconds or 0.0 for row in rows),
                mean_adaptation_seconds_per_unit=_mean(
                    [row.result.adaptation_seconds or 0.0 for row in rows]
                ),
                total_rollout_and_adaptation_seconds=sum(
                    row.rollout_and_adaptation_seconds for row in rows
                ),
                mean_rollout_and_adaptation_seconds=_mean(
                    [row.rollout_and_adaptation_seconds for row in rows]
                ),
                commits=commits,
                rollbacks=rollbacks,
                commit_rate=commits / len(rows) if adapting else None,
                rollback_rate=rollbacks / len(rows) if adapting else None,
                mean_phase_improvement=(
                    _mean(phase_improvements) if phase_improvements else None
                ),
                mean_action_drift=_mean(action_drifts) if action_drifts else None,
                adaptation_token_mass=token_mass,
                gradient_steps=sum(row.gradient_steps for row in rows),
                successes_per_1000_adaptation_tokens=(
                    successes * 1000.0 / token_mass if token_mass > 0 else None
                ),
            )
        )

    comparisons: list[M5StudyPairedComparison] = []
    left_condition = "correct_phase"
    left_rows = [outcomes[unit_id][left_condition] for unit_id in ordered_units]
    for right_condition in M5_PAIRED_CONDITIONS:
        if right_condition == left_condition:
            continue
        right_rows = [outcomes[unit_id][right_condition] for unit_id in ordered_units]
        left_only = sum(
            left.result.success and not right.result.success
            for left, right in zip(left_rows, right_rows, strict=True)
        )
        right_only = sum(
            right.result.success and not left.result.success
            for left, right in zip(left_rows, right_rows, strict=True)
        )
        comparisons.append(
            M5StudyPairedComparison(
                left_condition=left_condition,
                right_condition=right_condition,
                unit_count=len(ordered_units),
                success_rate_difference=(left_only - right_only) / len(ordered_units),
                left_only_successes=left_only,
                right_only_successes=right_only,
                tied_outcomes=len(ordered_units) - left_only - right_only,
                mean_policy_steps_difference=_mean(
                    [
                        left.result.policy_steps - right.result.policy_steps
                        for left, right in zip(left_rows, right_rows, strict=True)
                    ]
                ),
            )
        )

    return M5StudySummary(
        passed=True,
        paper_statistics_eligible=True,
        study_id=str(manifest["study_id"]),
        study_type=str(manifest["study_type"]),
        shift_class=str(manifest["shift_class"]),
        unit_count=len(raw_units),
        distinct_task_count=len(tasks),
        distinct_action_seed_count=len(seeds),
        unit_audits=tuple(unit_audits),
        conditions=tuple(condition_summaries),
        paired_comparisons=tuple(comparisons),
        violations=(),
    )
