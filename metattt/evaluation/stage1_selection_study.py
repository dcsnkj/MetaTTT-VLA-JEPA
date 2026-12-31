"""Paired success-rate summaries and go/no-go decision for Stage 1 A."""

from __future__ import annotations

import math
import random
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from metattt.evaluation.stage1_selection import STAGE1_SELECTION_CONDITIONS


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class Stage1ConditionSummary:
    condition: str
    unit_count: int
    successes: int
    success_rate: float
    success_rate_ci95: tuple[float, float]


@dataclass(frozen=True, slots=True)
class Stage1ShiftDelta:
    shift_id: str
    unit_count: int
    oracle_k_success_rate: float
    all_data_success_rate: float
    delta_select: float
    paired_ci95: tuple[float, float]
    oracle_only_successes: int
    all_data_only_successes: int
    tied_outcomes: int


@dataclass(frozen=True, slots=True)
class Stage1SelectionStudySummary:
    passed: bool
    paper_statistics_eligible: bool
    decision: str
    study_id: str | None
    unit_count: int
    distinct_shift_count: int
    conditions: tuple[Stage1ConditionSummary, ...]
    shift_deltas: tuple[Stage1ShiftDelta, ...]
    aggregate_delta_select: float | None
    aggregate_paired_ci95: tuple[float, float] | None
    stable_positive_across_shifts: bool
    violations: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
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


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires values")
    position = probability * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def _paired_bootstrap_ci95(
    differences: Sequence[int], *, samples: int, seed: int
) -> tuple[float, float]:
    if not differences:
        raise ValueError("paired bootstrap requires observations")
    if samples < 1000:
        raise ValueError("bootstrap_samples must be at least 1000")
    generator = random.Random(seed)
    count = len(differences)
    estimates = []
    for _ in range(samples):
        estimates.append(
            sum(differences[generator.randrange(count)] for _ in range(count)) / count
        )
    estimates.sort()
    return _percentile(estimates, 0.025), _percentile(estimates, 0.975)


def _registration_violations(registration: Mapping[str, Any]) -> list[str]:
    violations: list[str] = []
    if registration.get("schema_version") != 1:
        violations.append("registration: schema_version must be 1")
    study_id = registration.get("study_id")
    if not isinstance(study_id, str) or not study_id.strip():
        violations.append("registration: study_id must be a non-empty string")
    if registration.get("selection_provenance") != "preregistered_outcome_blind":
        violations.append(
            "registration: selection_provenance must be 'preregistered_outcome_blind'"
        )
    if registration.get("post_selected") is not False:
        violations.append("registration: post_selected must be false")
    if registration.get("paper_statistics_eligible") is not True:
        violations.append("registration: paper_statistics_eligible must be true")
    if tuple(registration.get("conditions", ())) != STAGE1_SELECTION_CONDITIONS:
        violations.append("registration: conditions must be the canonical six-condition order")
    pool_digest = registration.get("pool_manifest_sha256")
    if not isinstance(pool_digest, str) or not _SHA256_RE.fullmatch(pool_digest):
        violations.append("registration: pool_manifest_sha256 must be a SHA-256 digest")
    minimum_shifts = registration.get("minimum_distinct_shifts")
    if (
        not isinstance(minimum_shifts, int)
        or isinstance(minimum_shifts, bool)
        or minimum_shifts < 2
    ):
        violations.append("registration: minimum_distinct_shifts must be at least 2")
    minimum_units = registration.get("minimum_units_per_shift")
    if not isinstance(minimum_units, int) or isinstance(minimum_units, bool) or minimum_units < 1:
        violations.append("registration: minimum_units_per_shift must be positive")
    threshold = registration.get("minimum_delta_select", 0.0)
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        violations.append("registration: minimum_delta_select must be numeric")
    if registration.get("require_each_shift_positive") is not True:
        violations.append("registration: require_each_shift_positive must be true")
    samples = registration.get("bootstrap_samples", 20000)
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1000:
        violations.append("registration: bootstrap_samples must be at least 1000")
    seed = registration.get("bootstrap_seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        violations.append("registration: bootstrap_seed must be an integer")
    runtime = registration.get("runtime")
    if not isinstance(runtime, Mapping) or not isinstance(
        runtime.get("update_steps"), int
    ) or runtime.get("update_steps", 0) <= 0:
        violations.append("registration: positive runtime.update_steps is required")
    units = registration.get("units")
    if not isinstance(units, list) or not units:
        violations.append("registration: units must be a non-empty list")
    return violations


def evaluate_stage1_selection_study(
    registration: Mapping[str, Any], outcomes: Sequence[Mapping[str, Any]]
) -> Stage1SelectionStudySummary:
    """Evaluate only a complete, paired, preregistered six-condition study.

    ``decision`` is ``not_evaluable`` until every frozen unit and condition is
    present and the study is explicitly marked complete.  A valid completed
    study returns ``go`` only when every shift exceeds the preregistered
    ``minimum_delta_select``; otherwise it returns ``no_go``.
    """

    violations = _registration_violations(registration)
    study_id = registration.get("study_id")
    expected_units: dict[str, Mapping[str, Any]] = {}
    raw_units = registration.get("units")
    if isinstance(raw_units, list):
        for index, raw in enumerate(raw_units):
            if not isinstance(raw, Mapping):
                violations.append(f"registration.units[{index}]: must be an object")
                continue
            unit_id = raw.get("unit_id")
            shift_id = raw.get("shift_id")
            plan_digest = raw.get("plan_sha256")
            if not isinstance(unit_id, str) or not unit_id.strip():
                violations.append(f"registration.units[{index}]: invalid unit_id")
                continue
            if unit_id in expected_units:
                violations.append(f"registration: duplicate unit_id {unit_id!r}")
                continue
            if not isinstance(shift_id, str) or not shift_id.strip():
                violations.append(f"registration.units[{index}]: invalid shift_id")
            if not isinstance(plan_digest, str) or not _SHA256_RE.fullmatch(plan_digest):
                violations.append(f"registration.units[{index}]: invalid plan_sha256")
            expected_units[unit_id] = raw

    observed: dict[str, dict[str, bool]] = {}
    for index, row in enumerate(outcomes):
        prefix = f"outcomes[{index}]"
        if not isinstance(row, Mapping):
            violations.append(f"{prefix}: must be an object")
            continue
        unit_id = row.get("unit_id")
        condition = row.get("condition")
        success = row.get("success")
        if unit_id not in expected_units:
            violations.append(f"{prefix}: unit_id is not preregistered")
            continue
        expected = expected_units[str(unit_id)]
        if row.get("shift_id") != expected.get("shift_id"):
            violations.append(f"{prefix}: shift_id differs from registration")
        if row.get("plan_sha256") != expected.get("plan_sha256"):
            violations.append(f"{prefix}: plan_sha256 differs from registration")
        if row.get("pool_manifest_sha256") != registration.get("pool_manifest_sha256"):
            violations.append(f"{prefix}: pool_manifest_sha256 differs from registration")
        report_digest = row.get("report_sha256")
        if not isinstance(report_digest, str) or not _SHA256_RE.fullmatch(report_digest):
            violations.append(f"{prefix}: report_sha256 must be a SHA-256 digest")
        if condition not in STAGE1_SELECTION_CONDITIONS:
            violations.append(f"{prefix}: unknown condition")
            continue
        if not isinstance(success, bool):
            violations.append(f"{prefix}: success must be boolean")
            continue
        if row.get("scientific_guard_passed") is not True:
            violations.append(f"{prefix}: scientific report guard did not pass")
        trigger_policy_step = row.get("trigger_policy_step")
        if not isinstance(trigger_policy_step, int) or isinstance(
            trigger_policy_step, bool
        ) or trigger_policy_step < 0:
            violations.append(f"{prefix}: valid trigger_policy_step is required")
        optimizer_steps = row.get("ttt_optimizer_steps")
        expected_optimizer_steps = (
            0
            if condition == "no_ttt"
            else (registration.get("runtime") or {}).get("update_steps")
        )
        if optimizer_steps != expected_optimizer_steps:
            violations.append(
                f"{prefix}: TTT optimizer steps differ from the frozen protocol"
            )
        unit_rows = observed.setdefault(str(unit_id), {})
        if condition in unit_rows:
            violations.append(f"{prefix}: duplicate unit/condition outcome")
        unit_rows[str(condition)] = success

    expected_conditions = set(STAGE1_SELECTION_CONDITIONS)
    for unit_id in expected_units:
        actual = set(observed.get(unit_id, {}))
        missing = sorted(expected_conditions - actual)
        if missing:
            violations.append(f"{unit_id}: missing conditions {missing}")
    shift_ids = {
        str(row.get("shift_id"))
        for row in expected_units.values()
        if isinstance(row.get("shift_id"), str)
    }
    minimum_shifts = registration.get("minimum_distinct_shifts")
    if isinstance(minimum_shifts, int) and len(shift_ids) < minimum_shifts:
        violations.append("study: distinct shift count is below the preregistered minimum")
    minimum_units = registration.get("minimum_units_per_shift")
    if isinstance(minimum_units, int):
        for shift_id in shift_ids:
            count = sum(row.get("shift_id") == shift_id for row in expected_units.values())
            if count < minimum_units:
                violations.append(
                    f"study: shift {shift_id!r} has fewer than minimum_units_per_shift"
                )

    complete_unit_ids = [
        unit_id
        for unit_id in expected_units
        if set(observed.get(unit_id, {})) == expected_conditions
    ]
    condition_summaries: list[Stage1ConditionSummary] = []
    for condition in STAGE1_SELECTION_CONDITIONS:
        values = [observed[unit_id][condition] for unit_id in complete_unit_ids]
        if values:
            successes = sum(values)
            condition_summaries.append(
                Stage1ConditionSummary(
                    condition=condition,
                    unit_count=len(values),
                    successes=successes,
                    success_rate=successes / len(values),
                    success_rate_ci95=_wilson_interval(successes, len(values)),
                )
            )

    bootstrap_samples = registration.get("bootstrap_samples", 20000)
    bootstrap_seed = registration.get("bootstrap_seed", 0)
    shift_deltas: list[Stage1ShiftDelta] = []
    all_differences: list[int] = []
    valid_bootstrap = (
        isinstance(bootstrap_samples, int)
        and bootstrap_samples >= 1000
        and isinstance(bootstrap_seed, int)
    )
    if valid_bootstrap:
        for shift_index, shift_id in enumerate(sorted(shift_ids)):
            unit_ids = [
                unit_id
                for unit_id in complete_unit_ids
                if expected_units[unit_id].get("shift_id") == shift_id
            ]
            if not unit_ids:
                continue
            oracle = [observed[unit_id]["oracle_k"] for unit_id in unit_ids]
            all_data = [observed[unit_id]["all_data"] for unit_id in unit_ids]
            differences = [int(left) - int(right) for left, right in zip(oracle, all_data)]
            all_differences.extend(differences)
            shift_deltas.append(
                Stage1ShiftDelta(
                    shift_id=shift_id,
                    unit_count=len(unit_ids),
                    oracle_k_success_rate=sum(oracle) / len(unit_ids),
                    all_data_success_rate=sum(all_data) / len(unit_ids),
                    delta_select=sum(differences) / len(unit_ids),
                    paired_ci95=_paired_bootstrap_ci95(
                        differences,
                        samples=bootstrap_samples,
                        seed=bootstrap_seed + shift_index,
                    ),
                    oracle_only_successes=sum(value == 1 for value in differences),
                    all_data_only_successes=sum(value == -1 for value in differences),
                    tied_outcomes=sum(value == 0 for value in differences),
                )
            )

    aggregate_delta = (
        sum(all_differences) / len(all_differences) if all_differences else None
    )
    aggregate_ci = (
        _paired_bootstrap_ci95(
            all_differences,
            samples=int(bootstrap_samples),
            seed=int(bootstrap_seed) + 100000,
        )
        if all_differences
        else None
    )
    threshold = registration.get("minimum_delta_select", 0.0)
    stable_positive = bool(shift_deltas) and isinstance(threshold, (int, float)) and all(
        row.delta_select > float(threshold) for row in shift_deltas
    )
    paper_eligible = not violations
    if not paper_eligible:
        decision = "not_evaluable"
    else:
        ci_gate = registration.get("require_aggregate_ci_lower_positive") is not True or (
            aggregate_ci is not None and aggregate_ci[0] > 0.0
        )
        decision = "go" if stable_positive and ci_gate else "no_go"
    return Stage1SelectionStudySummary(
        passed=not violations,
        paper_statistics_eligible=paper_eligible,
        decision=decision,
        study_id=str(study_id) if isinstance(study_id, str) else None,
        unit_count=len(complete_unit_ids),
        distinct_shift_count=len(shift_ids),
        conditions=tuple(condition_summaries),
        shift_deltas=tuple(shift_deltas),
        aggregate_delta_select=aggregate_delta,
        aggregate_paired_ci95=aggregate_ci,
        stable_positive_across_shifts=stable_positive,
        violations=tuple(violations),
    )
