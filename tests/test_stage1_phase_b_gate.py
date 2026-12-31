from __future__ import annotations

from copy import deepcopy

from metattt.scripts.audit_stage1_phase_b_gate import audit_reports, validate_plan


def _plan() -> dict:
    return {
        "schema_version": 1,
        "exploratory": True,
        "paper_statistics_eligible": False,
        "expected_project_revision": "a" * 40,
        "provenance": [{}, {}, {}],
        "environment": {"suite": "libero_spatial", "task_id": 3, "init_state_id": 0, "seed": 7},
        "shift": {
            "contact_perturbation": "hold_open_after_contact_and_stable_grasp",
            "contact_perturbation_steps": 20,
            "expected_phase": "manipulate",
            "expected_failure_type": "object_control_failure",
            "max_policy_steps": 120,
        },
        "adaptation": {
            "conditions": ["no_ttt", "correct_phase"],
            "selection_protocol": "deterministic_runtime_retrieval_with_cross_condition_lock_equality",
            "update_steps": 3,
        },
        "reports": {"no_ttt": "a.json", "correct_phase": "b.json"},
    }


def _report(condition: str) -> dict:
    lock = {
        "lock_id": "lock",
        "contact_perturbation_mode": "hold_open_after_contact_and_stable_grasp",
        "contact_perturbation_steps": 20,
        "diagnosed_phase": "manipulate",
        "update_steps": 3,
    }
    record = {
        "kind": "policy", "policy_step": 59, "phase": "manipulate",
        "should_adapt": True, "normalized_action": [0.0],
        "contact_perturbation": {"applied": True},
    }
    data = {
        "adapts": condition != "no_ttt",
        "train_video_ids": [] if condition == "no_ttt" else ["train"],
        "validation_video_ids": [] if condition == "no_ttt" else ["validation"],
        "actual_train_token_mass": [] if condition == "no_ttt" else [2.0],
        "validation_token_mass": [] if condition == "no_ttt" else [1.0],
    }
    transaction = {
        "committed": True, "rolled_back": False,
        "step_summary": {"steps": [{"task_loss": 1.0, "total_loss": 1.0, "gradient_norm": 0.5}] * 3},
    }
    return {
        "project_revision": "a" * 40,
        "condition": condition,
        "environment": {"suite": "libero_spatial", "task_id": 3, "init_state_id": 0, "seed": 7},
        "trigger": {
            "triggered": True, "policy_step": 59, "required_expected_phase": "manipulate",
            "candidates": [{"accepted_by_experiment": True, "phase_name": "manipulate", "failure_type": "object_control_failure", "policy_step": 59}],
        },
        "condition_plan": {"experiment_lock": lock, "retrieval_results": [{"video_id": "train"}], "condition_data": data},
        "adaptation": None if condition == "no_ttt" else {"transaction": transaction},
        "runtime": {
            "trainable_parameter_count": 0 if condition == "no_ttt" else 10,
            "action_chunk_discarded_after_commit": condition != "no_ttt",
            "contact_perturbation": {
                "mode": "hold_open_after_contact_and_stable_grasp", "configured_steps": 20,
                "applied_policy_steps": list(range(20)),
            },
        },
        "outcome": {"policy_steps": 120},
        "trace": [record],
    }


def test_phase_b_gate_accepts_real_update_and_zero_update_pair() -> None:
    plan = _plan()
    reports = {condition: _report(condition) for condition in ("no_ttt", "correct_phase")}
    assert validate_plan(plan) == ()
    assert audit_reports(plan, reports) == ()


def test_phase_b_gate_rejects_fake_success_and_prefix_drift() -> None:
    plan = _plan()
    reports = {condition: _report(condition) for condition in ("no_ttt", "correct_phase")}
    bad = deepcopy(reports)
    bad["correct_phase"]["adaptation"]["transaction"]["step_summary"]["steps"] = []
    bad["correct_phase"]["trace"][0]["normalized_action"] = [1.0]
    violations = audit_reports(plan, bad)
    assert "correct_phase: adaptation did not execute three optimizer steps" in violations
    assert "paired pre-adaptation rollout prefixes differ" in violations
