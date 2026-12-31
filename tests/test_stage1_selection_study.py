from __future__ import annotations

import copy

from metattt.evaluation.stage1_selection import STAGE1_SELECTION_CONDITIONS
from metattt.evaluation.stage1_selection_study import evaluate_stage1_selection_study


def _registration() -> dict:
    units = []
    for shift_id in ("appearance-light", "dynamics-friction"):
        for index in range(4):
            units.append(
                {
                    "unit_id": f"{shift_id}-{index}",
                    "shift_id": shift_id,
                    "plan_sha256": ("b" if shift_id.startswith("appearance") else "c")
                    * 64,
                }
            )
    return {
        "schema_version": 1,
        "study_id": "stage1-selection-v1",
        "selection_provenance": "preregistered_outcome_blind",
        "post_selected": False,
        "paper_statistics_eligible": True,
        "conditions": list(STAGE1_SELECTION_CONDITIONS),
        "pool_manifest_sha256": "a" * 64,
        "minimum_distinct_shifts": 2,
        "minimum_units_per_shift": 4,
        "minimum_delta_select": 0.0,
        "require_each_shift_positive": True,
        "require_aggregate_ci_lower_positive": False,
        "bootstrap_samples": 1000,
        "bootstrap_seed": 17,
        "runtime": {"update_steps": 3},
        "units": units,
    }


def _outcomes(registration: dict) -> list[dict]:
    rows = []
    for unit in registration["units"]:
        index = int(unit["unit_id"].rsplit("-", 1)[1])
        for condition in STAGE1_SELECTION_CONDITIONS:
            success = True
            if condition == "all_data":
                success = index >= 2
            elif condition == "oracle_k":
                success = True
            elif condition == "irrelevant_k":
                success = False
            rows.append(
                {
                    "unit_id": unit["unit_id"],
                    "shift_id": unit["shift_id"],
                    "condition": condition,
                    "success": success,
                    "plan_sha256": unit["plan_sha256"],
                    "pool_manifest_sha256": registration["pool_manifest_sha256"],
                    "report_sha256": "d" * 64,
                    "scientific_guard_passed": True,
                    "trigger_policy_step": 7,
                    "ttt_optimizer_steps": 0 if condition == "no_ttt" else 3,
                }
            )
    return rows


def test_go_requires_positive_delta_select_on_every_shift() -> None:
    registration = _registration()
    summary = evaluate_stage1_selection_study(registration, _outcomes(registration))
    assert summary.passed
    assert summary.paper_statistics_eligible
    assert summary.decision == "go"
    assert summary.stable_positive_across_shifts
    assert summary.aggregate_delta_select == 0.5
    assert [row.delta_select for row in summary.shift_deltas] == [0.5, 0.5]


def test_nonpositive_single_shift_forces_no_go() -> None:
    registration = _registration()
    outcomes = _outcomes(registration)
    for row in outcomes:
        if row["shift_id"] == "dynamics-friction" and row["condition"] == "all_data":
            row["success"] = True
    summary = evaluate_stage1_selection_study(registration, outcomes)
    assert summary.passed
    assert summary.decision == "no_go"
    assert not summary.stable_positive_across_shifts


def test_incomplete_study_is_not_evaluable_not_a_no_go() -> None:
    registration = _registration()
    outcomes = _outcomes(registration)[:-1]
    summary = evaluate_stage1_selection_study(registration, outcomes)
    assert not summary.passed
    assert not summary.paper_statistics_eligible
    assert summary.decision == "not_evaluable"
    assert any("missing conditions" in item for item in summary.violations)


def test_zero_optimizer_steps_make_adapting_condition_not_evaluable() -> None:
    registration = _registration()
    outcomes = _outcomes(registration)
    row = next(item for item in outcomes if item["condition"] == "oracle_k")
    row["ttt_optimizer_steps"] = 0
    summary = evaluate_stage1_selection_study(registration, outcomes)
    assert summary.decision == "not_evaluable"
    assert any("optimizer steps" in item for item in summary.violations)


def test_tampered_plan_digest_is_rejected() -> None:
    registration = _registration()
    outcomes = _outcomes(registration)
    tampered = copy.deepcopy(outcomes)
    tampered[0]["plan_sha256"] = "e" * 64
    summary = evaluate_stage1_selection_study(registration, tampered)
    assert summary.decision == "not_evaluable"
    assert any("plan_sha256 differs" in item for item in summary.violations)
