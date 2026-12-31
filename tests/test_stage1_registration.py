from __future__ import annotations

import json
from pathlib import Path

from metattt.evaluation.stage1_misleading import sha256_file
from metattt.evaluation.stage1_registration import (
    build_stage1_registration,
    compute_stage1_registration_sha256,
    validate_stage1_registration,
)
from metattt.evaluation.stage1_shifts import canonical_shift_catalog_sha256


def _write_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path, Path]:
    phase = tmp_path / "phase.json"
    videos = []
    for shift_id in ("shift-a", "shift-b"):
        for role in ("relevant", "irrelevant", "misleading"):
            for rank in range(1, 4):
                video_id = f"{shift_id}-{role}-{rank}"
                videos.append(
                    {
                        "video_id": video_id,
                        "video_path": f"/{video_id}",
                        "num_frames": 8,
                        "fps": 20.0,
                        "instruction": "pick object",
                        "phase_spans": [
                            {"phase_name": "contact", "start_frame": 2, "end_frame": 5}
                        ],
                    }
                )
    videos.extend(
        {
            "video_id": f"{shift_id}-validation",
            "video_path": f"/{shift_id}-validation",
            "num_frames": 8,
            "fps": 20.0,
            "instruction": "pick object",
            "phase_spans": [
                {"phase_name": "contact", "start_frame": 2, "end_frame": 5}
            ],
        }
        for shift_id in ("shift-a", "shift-b")
    )
    phase.write_text(json.dumps({"videos": videos}), encoding="utf-8")

    shifts_payload = {
        "schema_version": 1,
        "outcome_blind": True,
        "post_selected": False,
        "shifts": [
            {
                "shift_id": "shift-a",
                "family": "dynamics_contact_friction",
                "description": "a",
                "causal_hypothesis": "a",
                "application_rule": "a",
                "contact_action_perturbation": {"mode": "hold_open_after_contact", "steps": 5},
                "visual_shift": {"mode": "none"},
                "applies_identically_to_all_conditions": True,
            },
            {
                "shift_id": "shift-b",
                "family": "camera_viewpoint",
                "description": "b",
                "causal_hypothesis": "b",
                "application_rule": "b",
                "contact_action_perturbation": {"mode": "none", "steps": 0},
                "visual_shift": {"mode": "wrist_blackout"},
                "applies_identically_to_all_conditions": True,
            },
        ],
    }
    shifts = tmp_path / "shifts.json"
    shifts.write_text(json.dumps(shifts_payload), encoding="utf-8")

    labels = []
    for shift_id in ("shift-a", "shift-b"):
        for role in ("relevant", "irrelevant", "misleading"):
            for rank in range(1, 4):
                labels.append(
                    {
                        "shift_id": shift_id,
                        "video_id": f"{shift_id}-{role}-{rank}",
                        "role": role,
                        "rank": rank,
                        "rationale": role,
                        "label_source": "independent_blind_relevance_review",
                        "reviewer_id": "reviewer-2",
                        "outcome_blind": True,
                    }
                )
    pool_payload = {
        "schema_version": 1,
        "pool_id": "pool-v1",
        "source_phase_manifest_sha256": sha256_file(phase),
        "shift_catalog_sha256": canonical_shift_catalog_sha256(shifts_payload),
        "selection_provenance": "preregistered_outcome_blind",
        "post_selected": False,
        "paper_statistics_eligible": True,
        "validation_video_ids_by_shift": {
            "shift-a": ["shift-a-validation"],
            "shift-b": ["shift-b-validation"],
        },
        "relevance_review": {
            "bundle_id": "review-v1",
            "reviewer_id": "reviewer-2",
            "reviewed_at": "2026-09-10T11:00:00+08:00",
            "public_manifest_sha256": "b" * 64,
            "annotations_sha256": "c" * 64,
            "independent_blind_review": True,
            "reviewer_is_not_pool_builder": True,
            "reviewer_did_not_view_stage1_outcomes": True,
            "reviewer_used_only_public_bundle": True,
            "reviewer_was_not_shown_proposed_roles": True,
        },
        "labels": labels,
    }
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps(pool_payload), encoding="utf-8")
    units = tmp_path / "units.json"
    checkpoint = tmp_path / "runtime" / "checkpoints" / "model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    checkpoint_config = checkpoint.parent.parent / "config.yaml"
    checkpoint_config.write_text("model: local\n", encoding="utf-8")
    runtime_config = tmp_path / "runtime.yaml"
    runtime_config.write_text("metattt: {}\n", encoding="utf-8")
    units.write_text(
        json.dumps(
            {
                "outcome_blind": True,
                "post_selected": False,
                "minimum_units_per_shift": 1,
                "runtime": {
                    "runtime_output_root": ".runtime/study",
                    "checkpoint_path": str(checkpoint.absolute()),
                    "action_stats_key": "franka",
                    "update_steps": 3,
                },
                "units": [
                    {"unit_id": "a-1", "shift_id": "shift-a", "suite": "libero_spatial", "task_id": 1, "init_state_id": 0, "action_seed": 7},
                    {"unit_id": "b-1", "shift_id": "shift-b", "suite": "libero_spatial", "task_id": 1, "init_state_id": 0, "action_seed": 7},
                ],
            }
        ),
        encoding="utf-8",
    )
    model_preflight = tmp_path / "model_preflight.json"
    model_preflight.write_text(
        json.dumps(
            {
                "run_kind": "real_checkpoint_stage1_model_load_preflight",
                "validation_passed": True,
                "project_revision": "a" * 40,
                "checkpoint": {
                    "path": str(checkpoint.absolute()),
                    "realpath": str(checkpoint.resolve()),
                    "bytes": checkpoint.stat().st_size,
                    "config_path": str(checkpoint_config.resolve()),
                    "config_sha256": sha256_file(checkpoint_config),
                },
                "runtime_config": {
                    "path": str(runtime_config.resolve()),
                    "sha256": sha256_file(runtime_config),
                },
                "model": {
                    "action_stats_key": "franka",
                },
            }
        ),
        encoding="utf-8",
    )
    shift_preflight = tmp_path / "shift_preflight.json"
    shift_preflight.write_text(
        json.dumps(
            {
                "run_kind": "real_libero_stage1_shift_preflight",
                "validation_passed": True,
                "project_revision": "a" * 40,
                "shift_catalog_sha256": canonical_shift_catalog_sha256(
                    shifts_payload
                ),
            }
        ),
        encoding="utf-8",
    )
    return pool, phase, shifts, units, model_preflight, shift_preflight


def test_registration_freezes_pool_plans_units_and_six_conditions(tmp_path: Path) -> None:
    pool, phase, shifts, units, model_preflight, shift_preflight = _write_inputs(tmp_path)
    registration = build_stage1_registration(
        pool,
        phase,
        shifts,
        units,
        model_preflight,
        shift_preflight,
        study_id="study-v1",
        registered_at="2026-09-10T12:00:00+08:00",
        expected_project_revision="a" * 40,
        random_seeds_by_shift={"shift-a": 5, "shift-b": 5},
    )
    assert validate_stage1_registration(registration) == ()
    assert registration["registration_sha256"] == compute_stage1_registration_sha256(registration)
    assert len(registration["plans"]) == 2
    assert len(registration["units"][0]["reports"]) == 6


def test_registration_rejects_pool_without_independent_review(tmp_path: Path) -> None:
    pool, phase, shifts, units, model_preflight, shift_preflight = _write_inputs(tmp_path)
    payload = json.loads(pool.read_text(encoding="utf-8"))
    payload.pop("relevance_review")
    pool.write_text(json.dumps(payload), encoding="utf-8")
    try:
        build_stage1_registration(
            pool,
            phase,
            shifts,
            units,
            model_preflight,
            shift_preflight,
            study_id="study-v1",
            registered_at="2026-09-10T12:00:00+08:00",
            expected_project_revision="a" * 40,
            random_seeds_by_shift={"shift-a": 5, "shift-b": 5},
        )
    except ValueError as error:
        assert "not paper ready" in str(error)
    else:
        raise AssertionError("registration must reject non-independent pool")


def test_registration_rejects_unloaded_checkpoint_preflight(tmp_path: Path) -> None:
    pool, phase, shifts, units, model_preflight, shift_preflight = _write_inputs(tmp_path)
    payload = json.loads(model_preflight.read_text(encoding="utf-8"))
    payload["validation_passed"] = False
    model_preflight.write_text(json.dumps(payload), encoding="utf-8")
    try:
        build_stage1_registration(
            pool,
            phase,
            shifts,
            units,
            model_preflight,
            shift_preflight,
            study_id="study-v1",
            registered_at="2026-09-10T12:00:00+08:00",
            expected_project_revision="a" * 40,
            random_seeds_by_shift={"shift-a": 5, "shift-b": 5},
        )
    except ValueError as error:
        assert "model-load preflight" in str(error)
    else:
        raise AssertionError("registration must reject an unloaded checkpoint")


def test_registration_rejects_action_statistics_mismatch(tmp_path: Path) -> None:
    pool, phase, shifts, units, model_preflight, shift_preflight = _write_inputs(tmp_path)
    payload = json.loads(model_preflight.read_text(encoding="utf-8"))
    payload["model"]["action_stats_key"] = "libero_no_noops"
    model_preflight.write_text(json.dumps(payload), encoding="utf-8")
    try:
        build_stage1_registration(
            pool,
            phase,
            shifts,
            units,
            model_preflight,
            shift_preflight,
            study_id="study-v1",
            registered_at="2026-09-10T12:00:00+08:00",
            expected_project_revision="a" * 40,
            random_seeds_by_shift={"shift-a": 5, "shift-b": 5},
        )
    except ValueError as error:
        assert "action statistics" in str(error)
    else:
        raise AssertionError("registration must reject action-statistics drift")
