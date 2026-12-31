import copy

from metattt.scripts.build_stage1_units_from_eligibility import (
    SELECTION_RULE,
    assert_selection_matches_summary,
    build_template,
    build_unit_id,
    derive_selection,
    validate_inputs,
)

REVISION = "a" * 40


def _plan():
    units = [
        {
            "unit_key": f"spatial3-init{20 + index}-seed7",
            "suite": "libero_spatial",
            "task_id": 3,
            "init_state_id": 20 + index,
            "seed": 7,
        }
        for index in range(3)
    ]
    return {
        "schema_version": 1,
        "study_id": "screen",
        "outcome_blind": True,
        "post_selected": False,
        "paper_statistics_eligible": False,
        "expected_project_revision": REVISION,
        "minimum_eligible_per_shift": 2,
        "exclusion_rule": "no calibration or closed studies",
        "runtime": {
            "checkpoint_path": "/checkpoint.pt",
            "runtime_config": "configs/metattt_adaptation.example.yaml",
            "action_stats_key": "franka",
            "max_policy_steps": 120,
            "num_wait_steps": 10,
        },
        "candidate_units": units,
        "shifts": [
            {
                "shift_id": "dynamics-stable-grasp-open-hold-20-v1",
                "expected_phase": "manipulate",
                "contact_perturbation": "hold_open_after_contact_and_stable_grasp",
                "contact_perturbation_steps": 20,
                "visual_shift_mode": "none",
            },
            {
                "shift_id": "camera-wrist-darken-76-v1",
                "expected_phase": "any",
                "contact_perturbation": "none",
                "contact_perturbation_steps": 0,
                "visual_shift_mode": "wrist_darken_76",
            },
        ],
    }


def _status(plan):
    results = []
    for shift in plan["shifts"]:
        for index, unit in enumerate(plan["candidate_units"]):
            results.append(
                {
                    "job_id": f"{shift['shift_id']}--{unit['unit_key']}",
                    "shift_id": shift["shift_id"],
                    "suite": unit["suite"],
                    "task_id": unit["task_id"],
                    "init_state_id": unit["init_state_id"],
                    "seed": unit["seed"],
                    "exit_code": 0,
                    "guard_violations": [],
                    "eligible": index != 1,
                    "trigger_policy_step": 50 + index,
                }
            )
    return {
        "study_id": plan["study_id"],
        "plan_sha256": "b" * 64,
        "execution_revision": plan["expected_project_revision"],
        "study_complete": True,
        "failed_jobs": 0,
        "aborted_early": False,
        "results": results,
    }


def _summary(plan, status):
    selection = derive_selection(plan, status)
    return {
        "study_id": plan["study_id"],
        "plan_sha256": status["plan_sha256"],
        "execution_revision": plan["expected_project_revision"],
        "outcome_blind": True,
        "paper_statistics_eligible": False,
        "eligibility_passed": True,
        "selection_rule": SELECTION_RULE,
        "selected_units": selection,
    }


def test_derives_first_n_eligible_per_shift_in_frozen_order():
    plan = _plan()
    status = _status(plan)
    selection = derive_selection(plan, status)
    for shift in plan["shifts"]:
        rows = selection[shift["shift_id"]]
        assert [row["init_state_id"] for row in rows] == [20, 22]


def test_template_binds_provenance_and_keeps_outcome_blind_policy():
    plan = _plan()
    status = _status(plan)
    summary = _summary(plan, status)
    assert validate_inputs(plan, status, summary) == ()
    assert assert_selection_matches_summary(plan, status, summary) == ()
    template = build_template(
        plan,
        status,
        summary,
        template_id="stage1-selection-units-v5-confirmatory",
        frozen_at="2026-09-15T18:00:00+08:00",
        eligibility_plan_path=".runtime/plan.json",
        eligibility_plan_sha256="c" * 64,
        eligibility_status_path=".runtime/status.json",
        eligibility_status_sha256="d" * 64,
        eligibility_summary_path=".runtime/summary.json",
        eligibility_summary_sha256="e" * 64,
        runtime_output_root=".runtime/stage1_selection_dual_shift_v5",
        runtime_status_root=".runtime/stage1_selection_dual_shift_v5_status",
        libero_config_root=".runtime/stage1_selection_dual_shift_v5_libero_config",
        bootstrap_seed=1701,
        minimum_delta_select=0.0,
        require_aggregate_ci_lower_positive=True,
    )
    assert template["outcome_blind"] is True
    assert template["post_selected"] is False
    assert template["require_aggregate_ci_lower_positive"] is True
    assert template["minimum_units_per_shift"] == 2
    assert len(template["units"]) == 4
    assert template["eligibility_provenance"]["plan_sha256"] == "c" * 64
    assert [unit["unit_id"] for unit in template["units"]][:2] == [
        "dynamics-spatial3-init20-seed7",
        "dynamics-spatial3-init22-seed7",
    ]
    assert template["units"][2]["unit_id"] == "camera-spatial3-init20-seed7"


def test_rejects_hand_edited_summary_and_failed_screen():
    plan = _plan()
    status = _status(plan)
    summary = _summary(plan, status)
    tampered = copy.deepcopy(summary)
    tampered["selected_units"]["dynamics-stable-grasp-open-hold-20-v1"][1]["job_id"] = (
        "dynamics-stable-grasp-open-hold-20-v1--spatial3-init21-seed7"
    )
    assert assert_selection_matches_summary(plan, status, tampered)
    incomplete = copy.deepcopy(status)
    incomplete["failed_jobs"] = 1
    assert "status: eligibility screen recorded failed jobs" in validate_inputs(
        plan, incomplete, summary
    )


def test_unit_id_uses_shift_prefix_and_suite_tag():
    assert (
        build_unit_id("camera-wrist-darken-76-v1", "libero_spatial", 5, 31, 11)
        == "camera-spatial5-init31-seed11"
    )
