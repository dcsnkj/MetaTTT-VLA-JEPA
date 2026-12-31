from __future__ import annotations

from metattt.scripts.run_stage1_shift_trigger_calibration import (
    OBSERVE_ONLY_PHASE,
    audit_report,
    selected_gpu_ids,
    summarize,
    validate_plan,
)


def _plan() -> dict:
    jobs = []
    for steps in (8, 12, 20):
        for init_state_id in (0, 1):
            jobs.append(
                {
                    "job_id": f"s{steps}-i{init_state_id}",
                    "report": f".runtime/calibration/s{steps}-i{init_state_id}/report.json",
                    "suite": "libero_spatial",
                    "task_id": 3,
                    "init_state_id": init_state_id,
                    "seed": 7 + init_state_id,
                    "contact_perturbation": "hold_open_after_contact",
                    "contact_perturbation_steps": steps,
                    "expected_phase": OBSERVE_ONLY_PHASE,
                }
            )
    return {
        "schema_version": 1,
        "study_id": "calibration",
        "exploratory": True,
        "outcome_aware": True,
        "paper_statistics_eligible": False,
        "expected_project_revision": "a" * 40,
        "registered_contact_perturbation_mode": "hold_open_after_contact",
        "registered_strengths": [8, 12, 20],
        "runtime": {
            "checkpoint_path": "/checkpoint",
            "phase_bank_dir": "/bank",
            "runtime_config": "config.yaml",
            "output_root": ".runtime/calibration",
            "status_root": ".runtime/calibration_status",
            "libero_config_root": ".runtime/calibration_libero",
            "action_stats_key": "franka",
            "max_policy_steps": 250,
            "num_wait_steps": 10,
        },
        "provenance": [
            {"path": f"/{index}", "sha256": str(index) * 64}
            for index in range(3)
        ],
        "jobs": jobs,
    }


def test_gpu_selection_is_explicit_and_unique() -> None:
    assert selected_gpu_ids(2, "3,7") == (3, 7)


def test_plan_requires_balanced_registered_strength_ladder() -> None:
    assert validate_plan(_plan()) == ()
    invalid = _plan()
    invalid["jobs"].pop()
    assert "every strength must use the same calibration units" in validate_plan(invalid)


def test_plan_allows_a_frozen_shorter_evaluation_horizon() -> None:
    plan = _plan()
    plan["runtime"]["max_policy_steps"] = 120
    assert validate_plan(plan) == ()
    plan["runtime"]["max_policy_steps"] = 63
    assert "runtime.max_policy_steps must be between 64 and 250" in validate_plan(plan)


def test_report_audit_requires_observation_only_no_ttt() -> None:
    job = _plan()["jobs"][0]
    report = {
        "project_revision": "a" * 40,
        "condition": "no_ttt",
        "trigger": {
            "required_expected_phase": OBSERVE_ONLY_PHASE,
            "triggered": False,
            "policy_step": None,
            "candidates": [
                {"policy_step": 20, "accepted_by_experiment": False}
            ],
        },
        "adaptation": None,
        "runtime": {
            "trainable_parameter_count": 0,
            "contact_perturbation": {
                "mode": "hold_open_after_contact",
                "configured_steps": 8,
                "source_contact_policy_step": 10,
                "applied_policy_steps": list(range(11, 19)),
            },
        },
        "outcome": {"success": False},
    }
    assert audit_report(report, job, "a" * 40) == ()
    report["adaptation"] = {"unexpected": True}
    assert "observation-only calibration unexpectedly adapted" in audit_report(
        report, job, "a" * 40
    )


def test_summary_selects_lowest_qualified_strength() -> None:
    rows = []
    for steps, candidate_units, successes in ((8, 2, 3), (12, 3, 2), (20, 4, 0)):
        for unit in range(4):
            rows.append(
                {
                    "contact_perturbation_steps": steps,
                    "guard_violations": [],
                    "source_contact_policy_step": 10,
                    "applied_step_count": steps,
                    "success": unit < successes,
                    "candidates": (
                        [
                            {
                                "policy_step": 15,
                                "phase_name": "engage",
                                "failure_type": "grasp_engagement_failure",
                            }
                        ]
                        if unit < candidate_units
                        else []
                    ),
                }
            )
    summary = summarize(rows)
    assert summary["recommended_contact_perturbation_steps"] == 12
    assert summary["decision"] == "strength_candidate_found"
    assert summary["paper_statistics_eligible"] is False
