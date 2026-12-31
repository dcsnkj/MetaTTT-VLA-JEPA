from pathlib import Path

import pytest

from metattt.scripts.run_stage1_registered_study import (
    _logical_checkpoint_path,
    selected_gpu_ids,
    validate_stage1_report,
    validate_stage1_unit_reports,
)


def test_logical_checkpoint_path_preserves_runtime_symlink(tmp_path: Path) -> None:
    released = tmp_path / "released" / "checkpoints" / "model.pt"
    released.parent.mkdir(parents=True)
    released.write_bytes(b"weights")
    runtime = tmp_path / "runtime" / "checkpoints" / "model.pt"
    runtime.parent.mkdir(parents=True)
    runtime.symlink_to(released)

    selected = _logical_checkpoint_path(runtime)

    assert selected == runtime.absolute()
    assert selected != released.resolve()
    assert selected.resolve() == released.resolve()


def test_stage1_launcher_accepts_explicit_noncontiguous_gpu_ids() -> None:
    assert selected_gpu_ids(3, "3,5,7") == (3, 5, 7)
    assert selected_gpu_ids(3, None) == (0, 1, 2)


@pytest.mark.parametrize("gpu_ids", ["3,3", "3,8", "3", "three,4"])
def test_stage1_launcher_rejects_unsafe_gpu_id_lists(gpu_ids: str) -> None:
    with pytest.raises(ValueError):
        selected_gpu_ids(2, gpu_ids)


def _registration_and_report() -> tuple[dict, dict, dict]:
    plan_sha256 = "a" * 64
    pool_sha256 = "b" * 64
    unit = {
        "unit_id": "unit-a",
        "shift_id": "shift-a",
        "plan_sha256": plan_sha256,
    }
    registration = {
        "study_id": "stage1-v1",
        "registration_sha256": "c" * 64,
        "expected_project_revision": "d" * 40,
        "pool_manifest_sha256": pool_sha256,
        "runtime": {"action_stats_key": "franka", "update_steps": 3},
        "plans": {
            "shift-a": {
                "validation_video_ids": ["validation"],
                "selections": {
                    "no_ttt": [],
                    "all_data": ["r1", "i1", "m1"],
                    "random_k": ["r1", "i1", "m1"],
                    "oracle_k": ["r1", "r2", "r3"],
                    "irrelevant_k": ["i1", "i2", "i3"],
                    "mixed": ["r1", "i1", "m1"],
                },
            }
        },
    }
    report = {
        "run_kind": "real_libero_stage1_source_selection",
        "project_revision": "d" * 40,
        "condition": "oracle_k",
        "stage1_registration": {
            "study_id": "stage1-v1",
            "registration_sha256": "c" * 64,
            "unit_id": "unit-a",
            "shift_id": "shift-a",
            "plan_sha256": plan_sha256,
            "pool_manifest_sha256": pool_sha256,
        },
        "checkpoint": {"action_stats_key": "franka"},
        "trigger": {"triggered": True, "policy_step": 7},
        "condition_plan": {
            "condition": "oracle_k",
            "adapts": True,
            "train_video_ids": ["r1", "r2", "r3"],
            "validation_video_ids": ["validation"],
            "train_token_mass_by_video": [3.0, 3.0, 3.0],
            "validation_token_mass_by_video": [3.0],
            "plan_sha256": plan_sha256,
            "pool_manifest_sha256": pool_sha256,
        },
        "adaptation": {
            "transaction": {
                "committed": True,
                "rolled_back": False,
                "step_summary": {"steps": [{}, {}, {}]},
            }
        },
        "runtime": {
            "trainable_parameter_count": 10,
            "action_chunk_discarded_after_commit": True,
        },
        "outcome": {"success": True},
    }
    return registration, unit, report


def test_stage1_report_guard_requires_real_optimizer_steps() -> None:
    registration, unit, report = _registration_and_report()
    assert validate_stage1_report(
        report, registration=registration, unit=unit, condition="oracle_k"
    ) == ()
    report["adaptation"]["transaction"]["step_summary"]["steps"] = []
    violations = validate_stage1_report(
        report, registration=registration, unit=unit, condition="oracle_k"
    )
    assert any("optimizer steps" in item for item in violations)


def test_stage1_report_guard_rejects_silent_no_trigger() -> None:
    registration, unit, report = _registration_and_report()
    report["trigger"]["triggered"] = False
    report["trigger"]["policy_step"] = None
    violations = validate_stage1_report(
        report, registration=registration, unit=unit, condition="oracle_k"
    )
    assert any("did not trigger" in item for item in violations)


def test_stage1_paired_guard_requires_same_trigger_and_prefix() -> None:
    _, _, report = _registration_and_report()
    reports = []
    for condition in (
        "no_ttt",
        "all_data",
        "random_k",
        "oracle_k",
        "irrelevant_k",
        "mixed",
    ):
        item = dict(report)
        item["condition"] = condition
        item["trace"] = [
            {
                "kind": "policy",
                "policy_step": 7,
                "normalized_action": [0.1],
                "simulator_action": [0.2],
                "phase": "engage",
            }
        ]
        reports.append(item)
    assert validate_stage1_unit_reports(reports) == ()
    reports[-1]["trigger"] = {"triggered": True, "policy_step": 8}
    assert any("trigger step differs" in item for item in validate_stage1_unit_reports(reports))
