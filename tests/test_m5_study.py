import copy
import json
import runpy
import sys
from pathlib import Path

import pytest

import metattt
from metattt.evaluation import (
    M5_PAIRED_CONDITIONS,
    M5StudySummary,
    compute_m5_study_registration_sha256,
    compute_m5_unit_registration_sha256,
    evaluate_m5_study,
)


REVISION = "a" * 40
ELIGIBLE = "preregistered_outcome_blind"
STUDY_TYPE = "preregistered_controlled_shift"
SHIFT_CLASS = "dynamics_contact_friction"
SHIFT_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
CHECKPOINT_ID = "/models/vla-jepa.pt:100"


def _expected_lock(
    suite: str,
    task_id: int,
    init_state_id: int,
    action_seed: int,
) -> dict:
    return {
        "checkpoint_id": CHECKPOINT_ID,
        "suite": suite,
        "task_id": task_id,
        "init_state_id": init_state_id,
        "action_seed": action_seed,
        "max_policy_steps": 180,
        "num_wait_steps": 10,
        "action_chunk_size": 7,
        "diagnosed_phase": "pre_contact",
        "wrong_phase_name": "contact",
        "wrong_phase_span_index": 0,
        "num_frames": 8,
        "tubelet_size": 2,
        "update_steps": 3,
        "learning_rate": 1e-5,
        "random_token_seed": action_seed,
        "contact_perturbation_mode": "hold_open_after_contact",
        "contact_perturbation_steps": 5,
        "split_protocol": "held_out_video",
        "retrieval_top_k": 3,
        "validation_video_count": 1,
    }


def _condition_success(condition: str, unit_index: int) -> bool:
    if condition == "no_ttt":
        return unit_index < 6
    if condition == "correct_phase":
        return True
    if condition == "full_video":
        return unit_index < 9
    if condition == "wrong_phase":
        return unit_index < 4
    if condition == "same_count_random":
        return True
    raise AssertionError(condition)


def _unit_identity(unit_index: int) -> tuple[str, int, int, int]:
    suite = "libero_goal"
    task_id = 9 + unit_index // 5
    init_state_id = unit_index % 5
    action_seed = 7 if unit_index % 2 == 0 else 11
    return suite, task_id, init_state_id, action_seed


def _condition_report(condition: str, unit_index: int) -> dict:
    suite, task_id, init_state_id, action_seed = _unit_identity(unit_index)
    unit_id = f"unit-{unit_index}"
    adapting = condition != "no_ttt"
    success = _condition_success(condition, unit_index)
    policy_steps = 100 if success else 180
    committed = adapting and condition != "wrong_phase" and success
    rolled_back = adapting and not committed

    reference_mass = [] if not adapting else [1.5, 1.5]
    actual_mass = [] if not adapting else [3.0, 3.0] if condition == "full_video" else [1.5, 1.5]
    protocol = {
        "no_ttt": "none",
        "correct_phase": "phase_selected_reference",
        "full_video": "fixed_video_explicit",
        "wrong_phase": "matched_phase_token_mass",
        "same_count_random": "matched_phase_token_mass",
    }[condition]
    plan = {
        "retrieval_results": [
            {"video_id": "a", "phase_name": "pre_contact"},
            {"video_id": "b", "phase_name": "pre_contact"},
            {"video_id": "c", "phase_name": "pre_contact"},
        ],
        "experiment_lock": {
            "lock_id": f"lock-{unit_id}",
            "checkpoint_id": CHECKPOINT_ID,
            "suite": suite,
            "task_id": task_id,
            "init_state_id": init_state_id,
            "action_seed": action_seed,
            "max_policy_steps": 180,
            "num_wait_steps": 10,
            "action_chunk_size": 7,
            "trigger_policy_step": 1,
            "diagnosed_phase": "pre_contact",
            "train_selections": [
                {"video_id": "a", "phase_name": "pre_contact"},
                {"video_id": "b", "phase_name": "pre_contact"},
            ],
            "validation_selections": [
                {"video_id": "c", "phase_name": "pre_contact"}
            ],
            "contact_perturbation_mode": "hold_open_after_contact",
            "contact_perturbation_steps": 5,
            "retrieval_top_k": 3,
            "num_frames": 8,
            "tubelet_size": 2,
            "update_steps": 3,
            "learning_rate": 1e-5,
            "random_token_seed": action_seed,
            "wrong_phase_name": "contact",
            "wrong_phase_span_index": 0,
            "split_protocol": "held_out_video",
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

    trace: list[dict] = []
    for step in range(policy_steps):
        record = {
            "kind": "policy",
            "policy_step": step,
            "normalized_action": [float(step)],
            "unnormalized_action": [float(step)],
            "simulator_action": [float(step)],
            "policy_simulator_action": [float(step)],
            "inference_step": False,
            "inference_seed": None,
            "chunk_offset": 0 if step == 0 else step % 7,
        }
        if 1 <= step <= 5:
            record["simulator_action"] = list(SHIFT_ACTION)
            record["contact_perturbation"] = {
                "applied": True,
                "source_contact_policy_step": 0,
                "application_index": step - 1,
            }
        if step == 0:
            record["inference_step"] = True
            record["inference_seed"] = action_seed
        if step == 2 and committed:
            record["inference_step"] = True
            record["chunk_offset"] = 0
        trace.append(record)

    adaptation = None
    if adapting:
        accepted = committed
        adaptation = {
            "seconds": 0.5,
            "transaction": {
                "committed": committed,
                "rolled_back": rolled_back,
                "step_summary": {
                    "steps": [
                        {"step": index, "task_loss": 1.0, "total_loss": 1.0}
                        for index in range(1, 4)
                    ]
                },
                "validation": {
                    "accepted": accepted,
                    "phase_improvement": 0.001 if accepted else -0.01,
                    "action_drift": 0.01 if accepted else 0.005,
                    "score": 1.0,
                },
                "failure_reason": None if accepted else "held-out phase loss did not improve",
            },
        }

    return {
        "schema_version": 1,
        "run_kind": "real_libero_condition_locked_metattt_smoke",
        "project_revision": REVISION,
        "condition": condition,
        "environment": {
            "suite": suite,
            "task_id": task_id,
            "init_state_id": init_state_id,
            "seed": action_seed,
            "instruction": f"task {task_id}",
        },
        "phase_bank": {
            "manifest_sha256": "ab" * 32,
            "annotation_attestation_sha256": "cd" * 32,
            "embeddings_sha256": "ef" * 32,
        },
        "trigger": {"triggered": True, "policy_step": 1},
        "condition_plan": plan,
        "adaptation": adaptation,
        "runtime": {
            "trainable_parameter_count": 0 if not adapting else 10,
            "action_chunk_discarded_after_commit": committed,
            "contact_perturbation": {
                "mode": "hold_open_after_contact",
                "configured_steps": 5,
                "source_contact_policy_step": 0,
                "applied_policy_steps": [1, 2, 3, 4, 5],
            },
        },
        "outcome": {
            "success": success,
            "policy_steps": policy_steps,
            "inference_calls": 10,
        },
        "timing": {
            "model_load_seconds": 2.0,
            "rollout_and_adaptation_seconds": 8.0 if not adapting else 9.0,
            "inference_seconds": [0.1] * 10,
        },
        "trace": trace,
    }


def _manifest(unit_count: int = 10) -> dict:
    units = []
    for index in range(unit_count):
        suite, task_id, init_state_id, action_seed = _unit_identity(index)
        units.append(
            {
                "unit_id": f"unit-{index}",
                "paper_statistics_eligible": True,
                "selection_provenance": ELIGIBLE,
                "post_selected": False,
                "controlled_probe": False,
                "study_type": STUDY_TYPE,
                "shift_class": SHIFT_CLASS,
                "registration_id": f"reg-{index}",
                "suite": suite,
                "task_id": task_id,
                "init_state_id": init_state_id,
                "action_seed": action_seed,
                "expected_lock": _expected_lock(
                    suite,
                    task_id,
                    init_state_id,
                    action_seed,
                ),
            }
        )
        units[-1]["registration_sha256"] = compute_m5_unit_registration_sha256(
            units[-1]
        )
    manifest = {
        "schema_version": 2,
        "study_id": "m5-paper-study-smoke",
        "paper_statistics_eligible": True,
        "selection_provenance": ELIGIBLE,
        "post_selected": False,
        "controlled_probe": False,
        "study_type": STUDY_TYPE,
        "shift_class": SHIFT_CLASS,
        "controlled_shift": {
            "shift_id": "post-contact-open-hold-5",
            "intervention": "contact_action_perturbation",
            "mode": "hold_open_after_contact",
            "steps": 5,
            "activation": "once_after_first_observed_real_target_contact",
            "simulator_action": list(SHIFT_ACTION),
            "applied_to_all_conditions": True,
        },
        "phase_bank": {
            "independently_labeled": True,
            "manifest_sha256": "ab" * 32,
            "annotation_attestation_sha256": "cd" * 32,
            "embeddings_sha256": "ef" * 32,
        },
        "expected_project_revision": REVISION,
        "minimum_eligible_units": 10,
        "minimum_distinct_tasks": 2,
        "minimum_distinct_action_seeds": 2,
        "units": units,
    }
    manifest["registration_sha256"] = compute_m5_study_registration_sha256(
        manifest
    )
    return manifest


def _valid_study() -> tuple[dict, dict[str, list[dict]]]:
    manifest = _manifest()
    reports = {
        unit["unit_id"]: [_condition_report(condition, unit_index) for condition in M5_PAIRED_CONDITIONS]
        for unit_index, unit in enumerate(manifest["units"])
    }
    return manifest, reports


def _valid_natural_study() -> tuple[dict, dict[str, list[dict]]]:
    manifest, reports = _valid_study()
    manifest["study_type"] = "natural_failure"
    manifest["shift_class"] = "natural"
    manifest["controlled_shift"] = None
    for unit in manifest["units"]:
        unit["study_type"] = "natural_failure"
        unit["shift_class"] = "natural"
        unit["expected_lock"]["contact_perturbation_mode"] = "none"
        unit["expected_lock"]["contact_perturbation_steps"] = 0
    for unit_reports in reports.values():
        for report in unit_reports:
            lock = report["condition_plan"]["experiment_lock"]
            lock["contact_perturbation_mode"] = "none"
            lock["contact_perturbation_steps"] = 0
            report["runtime"]["contact_perturbation"] = {
                "mode": "none",
                "configured_steps": 0,
                "source_contact_policy_step": None,
                "applied_policy_steps": [],
            }
            for record in report["trace"]:
                record["simulator_action"] = record["policy_simulator_action"]
                record.pop("contact_perturbation", None)
    for unit in manifest["units"]:
        unit["registration_sha256"] = compute_m5_unit_registration_sha256(unit)
    manifest["registration_sha256"] = compute_m5_study_registration_sha256(
        manifest
    )
    return manifest, reports


def test_valid_study_passes_and_reports_aggregates() -> None:
    manifest, reports = _valid_study()

    summary = evaluate_m5_study(manifest, reports)

    assert summary.passed
    assert summary.paper_statistics_eligible
    assert summary.study_id == manifest["study_id"]
    assert summary.study_type == STUDY_TYPE
    assert summary.shift_class == SHIFT_CLASS
    assert summary.unit_count == 10
    assert summary.distinct_task_count == 2
    assert summary.distinct_action_seed_count == 2
    assert all(unit_audit.passed for unit_audit in summary.unit_audits)
    assert not summary.violations

    conditions = {item.condition: item for item in summary.conditions}
    assert conditions["no_ttt"].successes == 6
    assert conditions["no_ttt"].success_rate == pytest.approx(0.6)
    assert conditions["correct_phase"].successes == 10
    assert conditions["full_video"].successes == 9
    assert conditions["wrong_phase"].successes == 4
    assert conditions["same_count_random"].successes == 10

    assert conditions["correct_phase"].rescue_count_vs_no_ttt == 4
    assert conditions["correct_phase"].negative_transfer_count_vs_no_ttt == 0
    assert conditions["wrong_phase"].negative_transfer_count_vs_no_ttt == 2
    assert conditions["wrong_phase"].rescue_count_vs_no_ttt == 0

    assert conditions["no_ttt"].total_policy_steps == 6 * 100 + 4 * 180
    assert conditions["correct_phase"].total_policy_steps == 1000
    assert conditions["full_video"].total_policy_steps == 1080
    assert conditions["wrong_phase"].total_policy_steps == 4 * 100 + 6 * 180
    assert conditions["same_count_random"].total_policy_steps == 1000
    assert conditions["no_ttt"].mean_policy_steps == pytest.approx(132.0)

    assert conditions["no_ttt"].total_adaptation_seconds == 0.0
    assert conditions["correct_phase"].total_adaptation_seconds == pytest.approx(5.0)
    assert conditions["correct_phase"].commits == 10
    assert conditions["full_video"].rollbacks == 1
    assert conditions["wrong_phase"].rollbacks == 10
    assert conditions["wrong_phase"].commit_rate == pytest.approx(0.0)
    assert conditions["correct_phase"].commit_rate == pytest.approx(1.0)

    assert conditions["correct_phase"].adaptation_token_mass == pytest.approx(30.0)
    assert conditions["full_video"].adaptation_token_mass == pytest.approx(60.0)
    assert conditions["wrong_phase"].adaptation_token_mass == pytest.approx(30.0)
    assert conditions["correct_phase"].gradient_steps == 30
    assert conditions["correct_phase"].total_inference_seconds == pytest.approx(10.0)
    assert conditions["correct_phase"].total_rollout_and_adaptation_seconds == pytest.approx(90.0)
    assert conditions["no_ttt"].total_rollout_and_adaptation_seconds == pytest.approx(80.0)

    comparisons = {item.right_condition: item for item in summary.paired_comparisons}
    no_ttt_comparison = comparisons["no_ttt"]
    assert no_ttt_comparison.left_only_successes == 4
    assert no_ttt_comparison.right_only_successes == 0
    assert no_ttt_comparison.success_rate_difference == pytest.approx(0.4)
    assert comparisons["same_count_random"].success_rate_difference == pytest.approx(0.0)
    assert comparisons["same_count_random"].tied_outcomes == 10
    wrong_comparison = comparisons["wrong_phase"]
    assert wrong_comparison.left_only_successes == 6
    assert wrong_comparison.success_rate_difference == pytest.approx(0.6)


def test_valid_study_dict_is_json_serializable() -> None:
    manifest, reports = _valid_study()

    summary = evaluate_m5_study(manifest, reports)

    json.dumps(summary.as_dict())
    assert summary.as_dict()["study_type"] == STUDY_TYPE
    assert summary.as_dict()["shift_class"] == SHIFT_CLASS


def test_valid_natural_failure_study_passes_without_intervention() -> None:
    manifest, reports = _valid_natural_study()

    summary = evaluate_m5_study(manifest, reports)

    assert summary.passed
    assert summary.study_type == "natural_failure"
    assert summary.shift_class == "natural"


def test_study_rejects_registration_digest_mismatch() -> None:
    manifest, reports = _valid_study()
    manifest["minimum_eligible_units"] = 11

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any(
        "manifest: registration_sha256 does not match frozen content" in message
        for message in summary.violations
    )


def test_study_rejects_unit_registration_digest_mismatch() -> None:
    manifest, reports = _valid_study()
    manifest["units"][0]["init_state_id"] = 99
    manifest["registration_sha256"] = compute_m5_study_registration_sha256(
        manifest
    )

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any(
        "unit-0: registration_sha256 does not match frozen content" in message
        for message in summary.violations
    )


def test_study_rejects_registered_lock_mismatch() -> None:
    manifest, reports = _valid_study()
    manifest["units"][0]["expected_lock"]["update_steps"] = 4
    manifest["units"][0]["registration_sha256"] = (
        compute_m5_unit_registration_sha256(manifest["units"][0])
    )
    manifest["registration_sha256"] = compute_m5_study_registration_sha256(
        manifest
    )

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any(
        "unit-0/correct_phase: experiment lock update_steps differs from registration"
        in message
        for message in summary.violations
    )


def test_study_rejects_phase_bank_digest_mismatch() -> None:
    manifest, reports = _valid_study()
    reports["unit-0"][0]["phase_bank"]["manifest_sha256"] = "ff" * 32

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any(
        "unit-0/no_ttt: phase_bank.manifest_sha256 differs from registration"
        in message
        for message in summary.violations
    )


def test_natural_failure_study_rejects_hidden_controlled_intervention() -> None:
    manifest, reports = _valid_study()
    manifest["study_type"] = "natural_failure"
    manifest["shift_class"] = "natural"
    manifest["controlled_shift"] = None
    for unit in manifest["units"]:
        unit["study_type"] = "natural_failure"
        unit["shift_class"] = "natural"

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("natural_failure report" in message for message in summary.violations)


def test_controlled_shift_rejects_report_intervention_mismatch() -> None:
    manifest, reports = _valid_study()
    for unit_reports in reports.values():
        for report in unit_reports:
            report["condition_plan"]["experiment_lock"][
                "contact_perturbation_mode"
            ] = "hold_closed_after_contact"
            report["runtime"]["contact_perturbation"][
                "mode"
            ] = "hold_closed_after_contact"

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any(
        "experiment lock contact perturbation differs from controlled_shift" in message
        for message in summary.violations
    )


def test_controlled_shift_rejects_trace_action_mismatch() -> None:
    manifest, reports = _valid_study()
    for unit_reports in reports.values():
        for report in unit_reports:
            for record in report["trace"]:
                if (record.get("contact_perturbation") or {}).get("applied"):
                    record["simulator_action"] = [0.0] * 7

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("trace does not match controlled_shift" in message for message in summary.violations)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda shift: shift.pop("shift_id"),
        lambda shift: shift.__setitem__("activation", "after_outcome"),
        lambda shift: shift.__setitem__("simulator_action", [0.0] * 6),
        lambda shift: shift.__setitem__("applied_to_all_conditions", False),
    ],
)
def test_controlled_shift_rejects_incomplete_registration(mutation) -> None:
    manifest, reports = _valid_study()
    mutation(manifest["controlled_shift"])

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("controlled_shift" in message for message in summary.violations)


def test_study_rejects_unit_design_that_differs_from_manifest() -> None:
    manifest, reports = _valid_study()
    manifest["units"][0]["study_type"] = "natural_failure"
    manifest["units"][1]["shift_class"] = "appearance"

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("unit-0: study_type differs" in message for message in summary.violations)
    assert any("unit-1: shift_class differs" in message for message in summary.violations)


def test_study_rejects_post_selected_unit() -> None:
    manifest, reports = _valid_study()
    manifest["units"][3]["post_selected"] = True

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert not summary.paper_statistics_eligible
    assert not summary.conditions
    assert any("post_selected must be false" in message for message in summary.violations)


def test_study_rejects_controlled_probe_and_engineering_selection() -> None:
    manifest, reports = _valid_study()
    manifest["selection_provenance"] = "outcome_blind_search"
    manifest["units"][0]["controlled_probe"] = True

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("selection_provenance" in message for message in summary.violations)
    assert any("controlled_probe must be false" in message for message in summary.violations)


def test_study_rejects_phase_bank_without_attestation_digest() -> None:
    manifest, reports = _valid_study()
    manifest["phase_bank"].pop("annotation_attestation_sha256")

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("annotation_attestation_sha256" in message for message in summary.violations)


def test_study_rejects_phase_bank_without_embeddings_digest() -> None:
    manifest, reports = _valid_study()
    manifest["phase_bank"].pop("embeddings_sha256")

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("embeddings_sha256" in message for message in summary.violations)


@pytest.mark.parametrize(
    ("field", "expected_text"),
    [
        ("minimum_eligible_units", "minimum_eligible_units"),
        ("minimum_distinct_tasks", "minimum_distinct_tasks"),
        ("minimum_distinct_action_seeds", "minimum_distinct_action_seeds"),
    ],
)
def test_study_rejects_too_small_minimum_gates(field: str, expected_text: str) -> None:
    manifest, reports = _valid_study()
    manifest[field] = 1

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any(expected_text in message for message in summary.violations)


def test_study_rejects_insufficient_unit_diversity() -> None:
    manifest, reports = _valid_study()
    for index, unit in enumerate(manifest["units"]):
        unit["task_id"] = 9
        unit["action_seed"] = 7
        for condition in M5_PAIRED_CONDITIONS:
            report = reports[unit["unit_id"]][M5_PAIRED_CONDITIONS.index(condition)]
            report["condition_plan"]["experiment_lock"]["task_id"] = 9
            report["condition_plan"]["experiment_lock"]["action_seed"] = 7
            report["environment"]["task_id"] = 9
            report["environment"]["seed"] = 7
            report["condition_plan"]["experiment_lock"]["lock_id"] = f"lock-{index}"

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert summary.distinct_task_count == 1
    assert summary.distinct_action_seed_count == 1
    assert any("distinct tasks" in message for message in summary.violations)
    assert any("distinct action seeds" in message for message in summary.violations)


def test_study_rejects_unit_that_fails_paired_audit() -> None:
    manifest, reports = _valid_study()
    reports["unit-2"][1]["condition_plan"]["experiment_lock"]["lock_id"] = "other-lock"

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("unit-2: paired audit" in message for message in summary.violations)
    assert not summary.conditions


def test_study_rejects_missing_report_set() -> None:
    manifest, reports = _valid_study()
    reports.pop("unit-5")

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("unit-5: report set is missing" in message for message in summary.violations)


def test_study_rejects_unknown_report_unit() -> None:
    manifest, reports = _valid_study()
    reports["ghost-unit"] = reports["unit-0"]

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("unknown units" in message for message in summary.violations)


def test_study_rejects_duplicate_units_and_locks() -> None:
    manifest, reports = _valid_study()
    manifest["units"].append(copy.deepcopy(manifest["units"][0]))

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("duplicate unit_id" in message for message in summary.violations)
    assert any("duplicate suite/task/init/action-seed unit" in message for message in summary.violations)


def test_study_rejects_project_revision_mismatch() -> None:
    manifest, reports = _valid_study()
    reports["unit-0"][0]["project_revision"] = "b" * 40

    summary = evaluate_m5_study(manifest, reports)

    assert not summary.passed
    assert any("project_revision differs" in message for message in summary.violations)


def test_study_does_not_mutate_inputs() -> None:
    manifest, reports = _valid_study()
    manifest_before = copy.deepcopy(manifest)
    reports_before = copy.deepcopy(reports)

    evaluate_m5_study(manifest, reports)

    assert manifest == manifest_before
    assert reports == reports_before


def _write_study_files(root: Path) -> dict:
    manifest, reports = _valid_study()
    report_root = root / "reports"
    unit_by_id = {unit["unit_id"]: unit for unit in manifest["units"]}
    for unit_id, unit_reports in reports.items():
        relative_paths = {}
        for report in unit_reports:
            report_path = Path(unit_id) / f"{report['condition']}.json"
            target = report_root / report_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(report), encoding="utf-8")
            relative_paths[report["condition"]] = str(Path("reports") / report_path)
        unit_by_id[unit_id]["reports"] = relative_paths
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return {
        "manifest_path": manifest_path,
        "manifest": manifest,
        "reports": reports,
    }


def test_summarize_script_writes_valid_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    study = _write_study_files(tmp_path)
    output_path = tmp_path / "summary.json"
    script_path = Path(metattt.__file__).parent / "scripts" / "summarize_m5_study.py"
    monkeypatch.setattr(sys, "argv", ["summarize_m5_study", str(study["manifest_path"]), "--output", str(output_path)])

    runpy.run_path(str(script_path), run_name="__main__")

    captured = capsys.readouterr()
    assert '"passed": true' in captured.out
    summary = json.loads(output_path.read_text(encoding="utf-8"))
    assert summary["passed"]
    assert summary["paper_statistics_eligible"]


def test_summarize_script_rejects_ineligible_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    study = _write_study_files(tmp_path)
    study["manifest"]["post_selected"] = True
    study["manifest_path"].write_text(json.dumps(study["manifest"]), encoding="utf-8")
    script_path = Path(metattt.__file__).parent / "scripts" / "summarize_m5_study.py"
    monkeypatch.setattr(sys, "argv", ["summarize_m5_study", str(study["manifest_path"])])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(script_path), run_name="__main__")

    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert '"passed": false' in captured.out
    assert "post_selected must be false" in captured.out
