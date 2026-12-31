from __future__ import annotations

import json
from pathlib import Path

from metattt.evaluation import (
    compute_m5_study_registration_sha256,
    compute_m5_unit_registration_sha256,
    evaluate_m5_study,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REGISTRATION_PATH = (
    REPOSITORY_ROOT / "configs" / "m5_controlled_contact_shift_reviewed_v1.json"
)
V2_REGISTRATION_PATH = (
    REPOSITORY_ROOT / "configs" / "m5_controlled_contact_shift_reviewed_v2.json"
)
V3_REGISTRATION_PATH = (
    REPOSITORY_ROOT / "configs" / "m5_controlled_contact_shift_reviewed_v3.json"
)


def test_controlled_shift_registration_is_frozen_and_eligible_before_reports() -> None:
    manifest = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))

    assert manifest["registration_sha256"] == compute_m5_study_registration_sha256(
        manifest
    )
    assert all(
        unit["registration_sha256"] == compute_m5_unit_registration_sha256(unit)
        for unit in manifest["units"]
    )
    assert len(manifest["units"]) == 10
    assert len({(unit["suite"], unit["task_id"]) for unit in manifest["units"]}) == 2
    assert {unit["action_seed"] for unit in manifest["units"]} == {7, 11}
    assert len(
        {
            (
                unit["suite"],
                unit["task_id"],
                unit["init_state_id"],
                unit["action_seed"],
            )
            for unit in manifest["units"]
        }
    ) == 10
    assert manifest["study_type"] == "preregistered_controlled_shift"
    assert manifest["shift_class"] == "dynamics_contact_friction"
    assert manifest["controlled_shift"]["mode"] == "hold_open_after_contact"
    assert manifest["controlled_shift"]["steps"] == 5
    assert manifest["phase_bank"]["manifest_sha256"] == (
        "35271cecd0c90101fa3103b62dc88ac5ea152f932e04ab6486c32b7353e35582"
    )
    assert manifest["phase_bank"]["embeddings_sha256"] == (
        "48938640284247faafd2977b895ad239734102af8e59babcc02089a88848f5ce"
    )

    summary = evaluate_m5_study(manifest, {})
    assert not summary.passed
    assert len(summary.violations) == 10
    assert all("report set is missing" in message for message in summary.violations)


def test_v2_registration_restarts_only_after_outcome_free_infrastructure_failure() -> None:
    manifest = json.loads(V2_REGISTRATION_PATH.read_text(encoding="utf-8"))

    assert manifest["registration_sha256"] == compute_m5_study_registration_sha256(
        manifest
    )
    assert all(
        unit["registration_sha256"] == compute_m5_unit_registration_sha256(unit)
        for unit in manifest["units"]
    )
    assert manifest["expected_project_revision"] == (
        "5f58dbd09a334c7fb4b9251b60142689dcd772f2"
    )
    assert manifest["previous_infrastructure_invalid_run"] == {
        "registration_id": "m5-controlled-contact-shift-reviewed-bank-v1",
        "registration_sha256": (
            "c0026b90f1fdfc944c6b26507f339c1c8e54652b90bd0e84ad82420053a020b0"
        ),
        "status_snapshot_sha256": (
            "6dd8299085b2f47ee81b4111fcf42ee0bf81da03ca5e4861b36fc6784c0c9459"
        ),
        "policy_report_count": 0,
        "observed_algorithm_outcomes": False,
        "reason": (
            "one concurrent LIBERO mkdir failure and eight workers blocked on the "
            "import-time interactive config prompt"
        ),
        "disposition": "terminated_without_retry_or_result_reuse",
    }
    protocol = manifest["frozen_inputs"]["libero_startup_protocol"]
    assert protocol["config_scope"] == "one_directory_per_gpu_worker"
    assert protocol["child_stdin"] == "DEVNULL"
    assert protocol["concurrent_real_import_preflight_passed"] is True
    assert manifest["runtime_output_root"].endswith("_v2")
    assert manifest["runtime_status_root"].endswith("_v2_status")
    assert all(
        "m5_controlled_contact_shift_reviewed_v2" in report
        for unit in manifest["units"]
        for report in unit["reports"].values()
    )

    summary = evaluate_m5_study(manifest, {})
    assert not summary.passed
    assert len(summary.violations) == 10
    assert all("report set is missing" in message for message in summary.violations)


def test_v3_registration_binds_both_outcome_free_failures_and_model_preflight() -> None:
    previous = json.loads(V2_REGISTRATION_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(V3_REGISTRATION_PATH.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == 2
    assert manifest["registration_sha256"] == compute_m5_study_registration_sha256(
        manifest
    )
    assert all(
        unit["registration_sha256"] == compute_m5_unit_registration_sha256(unit)
        for unit in manifest["units"]
    )
    assert manifest["expected_project_revision"] == (
        "eb1c03084e2297b8e68ed3eafa2bcdc08089b671"
    )
    assert len(manifest["units"]) == 10
    assert manifest["conditions"] == previous["conditions"]
    assert [unit["unit_id"] for unit in manifest["units"]] == [
        unit["unit_id"] for unit in previous["units"]
    ]
    assert [unit["expected_lock"] for unit in manifest["units"]] == [
        unit["expected_lock"] for unit in previous["units"]
    ]
    frozen = manifest["frozen_inputs"]
    assert frozen["execution_revision"] == manifest["expected_project_revision"]
    assert frozen["action_stats_key"] == "franka"
    assert frozen["model_load_preflight"] == {
        "report_path": (
            "/mnt/afs/liwenhao/agent/<USER>/MetaTTT_learn/VLA-JEPA/"
            ".runtime/m5_model_load_preflight_v3_final/report.json"
        ),
        "report_sha256": (
            "21cdb13cef99690fa6258242695228dfec5a06072e895a92ef35570bf1ea6207"
        ),
    }
    failures = manifest["previous_infrastructure_invalid_runs"]
    assert [failure["registration_id"] for failure in failures] == [
        "m5-controlled-contact-shift-reviewed-bank-v1",
        "m5-controlled-contact-shift-reviewed-bank-v2",
    ]
    assert all(failure["policy_report_count"] == 0 for failure in failures)
    assert all(failure["observed_algorithm_outcomes"] is False for failure in failures)
    assert manifest["runtime_output_root"] == (
        ".runtime/m5-controlled-contact-shift-reviewed-bank-v3"
    )
    assert manifest["runtime_status_root"] == (
        ".runtime/m5-controlled-contact-shift-reviewed-bank-v3_status"
    )
    assert all(
        "m5-controlled-contact-shift-reviewed-bank-v3" in report
        for unit in manifest["units"]
        for report in unit["reports"].values()
    )

    summary = evaluate_m5_study(manifest, {})
    assert not summary.passed
    assert len(summary.violations) == 10
    assert all("report set is missing" in message for message in summary.violations)
