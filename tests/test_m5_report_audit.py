import copy

from metattt.evaluation import M5_PAIRED_CONDITIONS, audit_m5_paired_reports


def _report(condition: str):
    adapting = condition != "no_ttt"
    committed = condition == "same_count_random"
    reference_mass = [] if not adapting else [1.5, 1.5]
    actual_mass = reference_mass
    protocol = {
        "no_ttt": "none",
        "correct_phase": "phase_selected_reference",
        "full_video": "fixed_video_explicit",
        "wrong_phase": "matched_phase_token_mass",
        "same_count_random": "matched_phase_token_mass",
    }[condition]
    if condition == "full_video":
        actual_mass = [3.0, 3.0]
    plan = {
        "retrieval_results": [{"video_id": "a", "phase_name": "pre_contact"}],
        "experiment_lock": {
            "lock_id": "locked",
            "task_id": 4,
            "trigger_policy_step": 1,
            "diagnosed_phase": "pre_contact",
            "contact_perturbation_mode": "hold_open_after_contact",
            "contact_perturbation_steps": 5,
        },
        "condition_data": {
            "condition": condition,
            "token_budget_protocol": protocol,
            "train_video_ids": [] if not adapting else ["a", "b"],
            "validation_video_ids": [] if not adapting else ["c"],
            "reference_train_token_mass": reference_mass,
            "actual_train_token_mass": actual_mass,
            "validation_token_mass": [] if not adapting else [1.5],
            "reference_overlap_mass": (
                [0.5, 0.5] if condition == "same_count_random" else None
            ),
        },
    }
    trace = [
        {
            "kind": "policy",
            "policy_step": 0,
            "normalized_action": [0.0],
            "unnormalized_action": [0.0],
            "simulator_action": [0.0],
            "inference_step": True,
            "inference_seed": 7,
            "chunk_offset": 0,
        },
        {
            "kind": "policy",
            "policy_step": 1,
            "normalized_action": [0.1],
            "unnormalized_action": [0.1],
            "simulator_action": [0.1],
            "inference_step": False,
            "inference_seed": None,
            "chunk_offset": 1,
        },
        {
            "kind": "policy",
            "policy_step": 2,
            "inference_step": committed,
            "chunk_offset": 0 if committed else 2,
        },
    ]
    adaptation = None
    if adapting:
        adaptation = {
            "seconds": 1.0,
            "transaction": {
                "committed": committed,
                "rolled_back": not committed,
                "validation": {"phase_improvement": 0.1, "action_drift": 0.01},
            },
        }
    return {
        "run_kind": "real_libero_condition_locked_metattt_smoke",
        "condition": condition,
        "trigger": {"triggered": True, "policy_step": 1},
        "condition_plan": plan,
        "adaptation": adaptation,
        "runtime": {
            "trainable_parameter_count": 0 if not adapting else 10,
            "action_chunk_discarded_after_commit": committed,
            "contact_perturbation": {
                "mode": "hold_open_after_contact",
                "configured_steps": 5,
            },
        },
        "outcome": {"success": True, "policy_steps": 3},
        "trace": trace,
    }


def _reports():
    return [_report(condition) for condition in M5_PAIRED_CONDITIONS]


def test_paired_report_audit_accepts_locked_matched_conditions() -> None:
    audit = audit_m5_paired_reports(_reports())

    assert audit.passed
    assert audit.lock_id == "locked"
    assert audit.trigger_policy_step == 1
    assert not audit.violations
    assert [item.condition for item in audit.conditions] == list(M5_PAIRED_CONDITIONS)
    random = audit.conditions[-1]
    assert random.committed
    assert random.actual_token_mass == (1.5, 1.5)


def test_paired_report_audit_rejects_lock_and_token_mass_mismatch() -> None:
    reports = _reports()
    reports[2]["condition_plan"]["experiment_lock"]["lock_id"] = "other"
    reports[3]["condition_plan"]["condition_data"]["actual_train_token_mass"] = [2.0, 1.5]

    audit = audit_m5_paired_reports(reports)

    assert not audit.passed
    assert "full_video: experiment lock id differs" in audit.violations
    assert "wrong_phase: token mass is not matched per video" in audit.violations


def test_paired_report_audit_rejects_stale_chunk_after_commit() -> None:
    reports = _reports()
    random = reports[-1]
    random["runtime"]["action_chunk_discarded_after_commit"] = False
    random["trace"][-1]["inference_step"] = False
    random["trace"][-1]["chunk_offset"] = 2

    audit = audit_m5_paired_reports(reports)

    assert not audit.passed
    assert "same_count_random: committed update kept a stale action chunk" in audit.violations
    assert (
        "same_count_random: first post-commit step did not generate a fresh chunk"
        in audit.violations
    )


def test_paired_report_audit_rejects_runtime_perturbation_mismatch() -> None:
    reports = _reports()
    reports[3]["runtime"]["contact_perturbation"]["configured_steps"] = 4

    audit = audit_m5_paired_reports(reports)

    assert not audit.passed
    assert (
        "wrong_phase: runtime contact perturbation steps differ from lock"
        in audit.violations
    )


def test_paired_report_audit_rejects_degenerate_random_control() -> None:
    reports = _reports()
    random_data = reports[-1]["condition_plan"]["condition_data"]
    random_data["reference_overlap_mass"] = [1.5, 1.5]

    audit = audit_m5_paired_reports(reports)

    assert not audit.passed
    assert (
        "same_count_random: random mask is identical to correct-phase mask"
        in audit.violations
    )


def test_paired_report_audit_does_not_mutate_inputs() -> None:
    reports = _reports()
    before = copy.deepcopy(reports)

    audit_m5_paired_reports(reports)

    assert reports == before


def test_paired_audit_rejects_phase_bank_preprocessing_or_split_drift() -> None:
    for field, value in (
        ("decode_size", [256, 256]), ("pre_context_frames", 4),
        ("post_context_frames", 4),
        ("phase_video_config_sha256", "changed"),
        ("source_selection", {"train_video_ids": ["other"]}),
        ("adaptation_view_protocol", "repeated_view"),
    ):
        reports = _reports()
        reports[2]["phase_bank"] = {field: value}
        audit = audit_m5_paired_reports(reports)
        assert not audit.passed
        assert f"full_video: phase-bank {field} differs from correct_phase" in audit.violations


def test_paired_audit_rejects_silently_changed_source_selection_mode() -> None:
    reports = _reports()
    reports[2]["condition_plan"]["source_selection_mode"] = "fixed_order_engineering_smoke"
    audit = audit_m5_paired_reports(reports)
    assert "full_video: source selection mode differs" in audit.violations
