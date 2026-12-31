from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from metattt.evaluation.stage1_relevance_review import (
    build_stage1_relevance_review_bundle,
    import_stage1_relevance_review,
    validate_stage1_relevance_review,
)
from metattt.evaluation.stage1_selection import audit_stage1_pool_manifest


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    videos = []
    for video_index in range(10):
        video_id = f"video-{video_index}"
        root = tmp_path / "videos" / video_id
        for view in ("agentview", "wrist"):
            directory = root / view
            directory.mkdir(parents=True)
            for frame_index in range(4):
                Image.new("RGB", (2, 2), (video_index, frame_index, 0)).save(
                    directory / f"{frame_index:06d}.png"
                )
        videos.append(
            {
                "video_id": video_id,
                "video_path": str(root),
                "num_frames": 4,
                "fps": 20.0,
                "instruction": f"candidate {video_index}",
                "phase_spans": [
                    {"phase_name": "contact", "start_frame": 1, "end_frame": 3}
                ],
                "metadata": {
                    "decoder": "multi_view_image_sequence",
                    "required_views": ["agentview", "wrist"],
                    "frame_pattern": "{frame_index:06d}.png",
                },
            }
        )
    phase = tmp_path / "phase.json"
    phase.write_text(json.dumps({"videos": videos}), encoding="utf-8")
    shifts = {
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
                "expected_phase": "contact",
                "contact_action_perturbation": {
                    "mode": "hold_open_after_contact",
                    "steps": 5,
                },
                "visual_shift": {"mode": "none"},
                "applies_identically_to_all_conditions": True,
            },
            {
                "shift_id": "shift-b",
                "family": "camera_viewpoint",
                "description": "b",
                "causal_hypothesis": "b",
                "application_rule": "b",
                "expected_phase": "any",
                "contact_action_perturbation": {"mode": "none", "steps": 0},
                "visual_shift": {"mode": "wrist_blackout"},
                "applies_identically_to_all_conditions": True,
            },
        ],
    }
    shift = tmp_path / "shifts.json"
    shift.write_text(json.dumps(shifts), encoding="utf-8")
    return phase, shift


def _complete(template: dict) -> dict:
    result = json.loads(json.dumps(template))
    result["review_status"] = "complete"
    result["provenance"] = {
        "reviewer_id": "reviewer-2",
        "reviewed_at": "2026-09-10T11:00:00+08:00",
        "reviewer_is_not_pool_builder": True,
        "reviewer_did_not_view_stage1_outcomes": True,
        "reviewer_used_only_public_bundle": True,
        "reviewer_was_not_shown_proposed_roles": True,
    }
    per_shift_counts: dict[tuple[str, str], int] = {}
    for index, row in enumerate(result["labels"]):
        role = ("relevant", "irrelevant", "misleading")[index % 3]
        key = (row["shift_id"], role)
        per_shift_counts[key] = per_shift_counts.get(key, 0) + 1
        row.update(
            {
                "role": role,
                "rank": per_shift_counts[key],
                "rationale": f"independent judgment {role}",
            }
        )
    return result


def test_blind_review_import_is_required_before_pool_is_paper_ready(tmp_path: Path) -> None:
    phase, shifts = _inputs(tmp_path)
    bundle = tmp_path / "bundle"
    built = build_stage1_relevance_review_bundle(
        phase,
        shifts,
        bundle,
        validation_video_ids_by_shift={"shift-a": ["video-9"], "shift-b": ["video-9"]},
    )
    assert built["candidate_count"] == 9
    template_path = bundle / "public" / "annotation_template.json"
    rejected = validate_stage1_relevance_review(bundle, template_path)
    assert not rejected["approved_for_pool_import"]

    completed_path = tmp_path / "completed.json"
    completed_path.write_text(
        json.dumps(_complete(json.loads(template_path.read_text(encoding="utf-8")))),
        encoding="utf-8",
    )
    approved = validate_stage1_relevance_review(bundle, completed_path)
    assert approved["approved_for_pool_import"]
    pool_path = tmp_path / "pool.json"
    imported = import_stage1_relevance_review(
        bundle, completed_path, pool_path, pool_id="pool-v1"
    )
    assert imported["approved_for_pool_import"]
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    audit = audit_stage1_pool_manifest(
        pool,
        k=3,
        mixed_counts={"relevant": 1, "irrelevant": 1, "misleading": 1},
        minimum_distinct_shifts=2,
    )
    assert audit.paper_ready


def test_validator_rejects_false_independence_attestation(tmp_path: Path) -> None:
    phase, shifts = _inputs(tmp_path)
    bundle = tmp_path / "bundle"
    build_stage1_relevance_review_bundle(
        phase,
        shifts,
        bundle,
        validation_video_ids_by_shift={"shift-a": ["video-9"], "shift-b": ["video-9"]},
    )
    template = json.loads(
        (bundle / "public" / "annotation_template.json").read_text(encoding="utf-8")
    )
    completed = _complete(template)
    completed["provenance"]["reviewer_is_not_pool_builder"] = False
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(completed), encoding="utf-8")
    audit = validate_stage1_relevance_review(bundle, path)
    assert not audit["approved_for_pool_import"]
    assert any("reviewer_is_not_pool_builder" in item for item in audit["violations"])
