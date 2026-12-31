from metattt.scripts.run_stage1_trigger_eligibility import (
    audit_report,
    expand_jobs,
    is_eligible,
    validate_plan,
)


def _job():
    return {
        "job_id": "dynamics-1",
        "shift_id": "dynamics-shift",
        "suite": "libero_spatial",
        "task_id": 3,
        "init_state_id": 25,
        "seed": 7,
        "expected_phase": "manipulate",
        "contact_perturbation": "hold_open_after_contact_and_stable_grasp",
        "contact_perturbation_steps": 20,
        "visual_shift_mode": "none",
        "report": ".runtime/screen/dynamics-1/report.json",
    }


def _report():
    return {
        "run_kind": "real_libero_trigger_eligibility_screen",
        "project_revision": "a" * 40,
        "condition": "no_ttt",
        "environment": {
            "suite": "libero_spatial",
            "task_id": 3,
            "init_state_id": 25,
            "seed": 7,
        },
        "trigger": {
            "required_expected_phase": "manipulate",
            "triggered": True,
            "policy_step": 61,
        },
        "condition_plan": None,
        "adaptation": None,
        "runtime": {
            "trainable_parameter_count": 0,
            "contact_perturbation": {
                "mode": "hold_open_after_contact_and_stable_grasp",
                "configured_steps": 20,
                "source_contact_policy_step": 40,
                "applied_policy_steps": [41, 42],
            },
        },
        "outcome": {
            "redacted_for_outcome_blind_screening": True,
            "success": None,
            "canonical_signal": None,
            "final_task_predicate": None,
            "final_reward": None,
            "final_done": None,
        },
        "trace": [
            {
                "kind": "policy",
                "policy_step": 61,
                "visual_shift": {"mode": "none", "applied": False},
            }
        ],
    }


def test_audit_accepts_redacted_exact_trigger_report():
    report = _report()
    job = _job()
    assert audit_report(report, job, "a" * 40) == ()
    assert is_eligible(report, job) is True


def test_audit_rejects_outcome_leakage_and_incomplete_application():
    report = _report()
    report["outcome"]["success"] = True
    report["trace"][0]["task_predicate"] = True
    violations = audit_report(report, _job(), "a" * 40)
    assert "outcome field success was not redacted" in violations
    assert "trace contains task outcome fields" in violations


def test_gated_shift_eligibility_is_arming_based_not_window_based():
    report = _report()
    perturbation = report["runtime"]["contact_perturbation"]
    # The screen stops at the accepted diagnosis, so only part of the
    # registered window is observable; arming is what makes the shift apply.
    assert perturbation["applied_policy_steps"] == [41, 42]
    assert is_eligible(report, _job()) is True
    perturbation["source_contact_policy_step"] = None
    assert is_eligible(report, _job()) is False
    perturbation["source_contact_policy_step"] = True
    assert is_eligible(report, _job()) is False


def test_ungated_shift_requires_trigger_without_any_perturbation():
    report = _report()
    report["runtime"]["contact_perturbation"] = {
        "mode": "none",
        "configured_steps": 0,
        "source_contact_policy_step": None,
        "applied_policy_steps": [],
    }
    job = _job()
    job["contact_perturbation"] = "none"
    job["contact_perturbation_steps"] = 0
    assert audit_report(report, job, "a" * 40) == ()
    assert is_eligible(report, job) is True
    report["runtime"]["contact_perturbation"]["applied_policy_steps"] = [7]
    assert is_eligible(report, job) is False


def test_plan_requires_outcome_blind_non_postselected_contract():
    job = _job()
    plan = {
        "schema_version": 1,
        "study_id": "screen",
        "outcome_blind": True,
        "post_selected": False,
        "paper_statistics_eligible": False,
        "expected_project_revision": "a" * 40,
        "minimum_eligible_per_shift": 1,
        "runtime": {
            "checkpoint_path": "/checkpoint",
            "phase_bank_dir": "/bank",
            "runtime_config": "runtime.yaml",
            "output_root": ".runtime/screen",
            "status_root": ".runtime/screen-status",
            "libero_config_root": ".runtime/screen-config",
            "action_stats_key": "franka",
            "max_policy_steps": 120,
            "num_wait_steps": 10,
        },
        "jobs": [job],
    }
    assert validate_plan(plan) == ()
    plan["outcome_blind"] = False
    assert validate_plan(plan)


def test_compact_unit_shift_grid_expands_in_frozen_order():
    plan = {
        "runtime": {"output_root": ".runtime/screen"},
        "candidate_units": [
            {
                "unit_key": "spatial3-init25-seed7",
                "suite": "libero_spatial",
                "task_id": 3,
                "init_state_id": 25,
                "seed": 7,
            }
        ],
        "shifts": [
            {
                "shift_id": "dynamics",
                "expected_phase": "manipulate",
                "contact_perturbation": "hold_open_after_contact_and_stable_grasp",
                "contact_perturbation_steps": 20,
                "visual_shift_mode": "none",
            },
            {
                "shift_id": "camera",
                "expected_phase": "any",
                "contact_perturbation": "none",
                "contact_perturbation_steps": 0,
                "visual_shift_mode": "wrist_darken_76",
            },
        ],
    }
    jobs = expand_jobs(plan)
    assert [job["shift_id"] for job in jobs] == ["dynamics", "camera"]
    assert jobs[1]["report"] == (
        ".runtime/screen/camera/spatial3-init25-seed7/report.json"
    )
