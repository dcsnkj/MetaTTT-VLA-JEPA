from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from metattt.evaluation import (
    compute_m5_study_registration_sha256,
    compute_m5_unit_registration_sha256,
)
from metattt.scripts.build_m5_recovery_registration import main


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def recovery_inputs(tmp_path: Path) -> tuple[Path, Path, Path, dict]:
    registration = tmp_path / "project" / "configs" / "previous.json"
    manifest = {
        "schema_version": 2,
        "study_id": "previous",
        "registration_id": "previous",
        "registration_sha256": "a" * 64,
        "registered_at": "2026-09-10T09:22:30+08:00",
        "expected_project_revision": "b" * 40,
        "runtime_output_root": ".runtime/previous",
        "runtime_status_root": ".runtime/previous_status",
        "frozen_inputs": {},
        "conditions": ["no_ttt", "correct_phase"],
        "units": [
            {
                "unit_id": "unit-1",
                "registration_id": "previous-unit-1",
                "registration_sha256": "c" * 64,
                "reports": {
                    "no_ttt": "../.runtime/previous/unit-1/no_ttt/report.json",
                    "correct_phase": (
                        "../.runtime/previous/unit-1/correct_phase/report.json"
                    ),
                },
            }
        ],
        "previous_infrastructure_invalid_run": {
            "registration_id": "v1",
            "observed_algorithm_outcomes": False,
        },
    }
    snapshot = tmp_path / "snapshot.json"
    preflight = tmp_path / "preflight.json"
    write_json(registration, manifest)
    write_json(
        snapshot,
        {"total_jobs": 50, "completed_jobs": 50, "failed_jobs": 50},
    )
    write_json(
        preflight,
        {
            "run_kind": "real_checkpoint_m5_model_load_preflight",
            "validation_passed": True,
            "project_revision": "d" * 40,
            "model": {"action_stats_key": "franka"},
        },
    )
    return registration, snapshot, preflight, manifest


def invoke_builder(
    monkeypatch: pytest.MonkeyPatch,
    registration: Path,
    snapshot: Path,
    preflight: Path,
    output: Path,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_m5_recovery_registration.py",
            "--previous-registration",
            str(registration),
            "--previous-status-snapshot",
            str(snapshot),
            "--model-load-preflight",
            str(preflight),
            "--study-id",
            "recovery-v3",
            "--registered-at",
            "2026-09-10T14:00:00+08:00",
            "--expected-project-revision",
            "d" * 40,
            "--output",
            str(output),
        ],
    )
    main()


def test_recovery_registration_uses_project_relative_runtime_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registration, snapshot, preflight, _ = recovery_inputs(tmp_path)
    output = tmp_path / "project" / "configs" / "recovery.json"

    invoke_builder(monkeypatch, registration, snapshot, preflight, output)

    recovered = json.loads(output.read_text(encoding="utf-8"))
    assert recovered["schema_version"] == 2
    assert recovered["runtime_output_root"] == ".runtime/recovery-v3"
    assert recovered["runtime_status_root"] == ".runtime/recovery-v3_status"
    assert recovered["expected_project_revision"] == "d" * 40
    assert recovered["frozen_inputs"]["action_stats_key"] == "franka"
    assert recovered["registration_sha256"] == compute_m5_study_registration_sha256(
        recovered
    )
    assert all(
        unit["registration_sha256"] == compute_m5_unit_registration_sha256(unit)
        for unit in recovered["units"]
    )
    assert len(recovered["previous_infrastructure_invalid_runs"]) == 2
    assert all(
        "../.runtime/recovery-v3" in report
        for report in recovered["units"][0]["reports"].values()
    )


def test_recovery_refuses_when_any_registered_policy_report_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registration, snapshot, preflight, manifest = recovery_inputs(tmp_path)
    report = registration.parent / manifest["units"][0]["reports"]["no_ttt"]
    write_json(report.resolve(), {"success": False})

    with pytest.raises(ValueError, match="produced policy reports"):
        invoke_builder(
            monkeypatch,
            registration,
            snapshot,
            preflight,
            tmp_path / "project" / "configs" / "recovery.json",
        )
