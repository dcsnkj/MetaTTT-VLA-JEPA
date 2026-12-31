from __future__ import annotations

import copy

import pytest

from metattt.evaluation.stage1_selection import (
    STAGE1_SELECTION_CONDITIONS,
    audit_stage1_pool_manifest,
    audit_stage1_selection_plan,
    build_stage1_selection_plan,
)


def _pool() -> dict:
    labels = []
    for shift_id in ("appearance-light", "dynamics-friction"):
        for role in ("relevant", "irrelevant", "misleading"):
            for rank in range(1, 4):
                labels.append(
                    {
                        "shift_id": shift_id,
                        "video_id": f"{shift_id}-{role}-{rank}",
                        "role": role,
                        "rank": rank,
                        "rationale": f"frozen {role} definition",
                        "label_source": "independent_blind_relevance_review",
                        "reviewer_id": "reviewer-2",
                        "outcome_blind": True,
                    }
                )
    return {
        "schema_version": 1,
        "pool_id": "stage1-pool-v1",
        "source_phase_manifest_sha256": "a" * 64,
        "selection_provenance": "preregistered_outcome_blind",
        "post_selected": False,
        "paper_statistics_eligible": True,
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
        "validation_video_ids_by_shift": {
            "appearance-light": ["appearance-held-out"],
            "dynamics-friction": ["dynamics-held-out"],
        },
        "labels": labels,
    }


def test_pool_requires_all_three_roles_across_multiple_shifts() -> None:
    manifest = _pool()
    manifest["labels"] = [
        row for row in manifest["labels"] if row["role"] != "misleading"
    ]
    audit = audit_stage1_pool_manifest(
        manifest,
        k=3,
        mixed_counts={"relevant": 1, "irrelevant": 1, "misleading": 1},
        minimum_distinct_shifts=2,
    )
    assert not audit.passed
    assert not audit.paper_ready
    assert any("mixed requires 1 misleading" in item for item in audit.violations)


def test_builder_separates_source_video_controls_from_token_controls() -> None:
    plan = build_stage1_selection_plan(
        _pool(),
        shift_id="appearance-light",
        k=3,
        random_seed=5,
        mixed_counts={"relevant": 1, "irrelevant": 1, "misleading": 1},
        minimum_distinct_shifts=2,
    )
    assert tuple(plan.selections) == STAGE1_SELECTION_CONDITIONS
    assert plan.selections["no_ttt"] == ()
    assert len(plan.selections["all_data"]) == 9
    assert all("-relevant-" in item for item in plan.selections["oracle_k"])
    assert all("-irrelevant-" in item for item in plan.selections["irrelevant_k"])
    assert {item.rsplit("-", 1)[0].rsplit("-", 1)[1] for item in plan.selections["mixed"]} == {
        "relevant",
        "irrelevant",
        "misleading",
    }
    assert len(plan.selections["random_k"]) == 3
    assert len(set(plan.selections["random_k"])) == 3
    assert plan.validation_video_ids == ("appearance-held-out",)


def test_plan_audit_rejects_post_registration_video_change() -> None:
    expected = build_stage1_selection_plan(
        _pool(),
        shift_id="appearance-light",
        k=3,
        random_seed=5,
        mixed_counts={"relevant": 1, "irrelevant": 1, "misleading": 1},
        minimum_distinct_shifts=2,
    )
    serialized = expected.as_dict()
    serialized["selections"] = copy.deepcopy(serialized["selections"])
    serialized["selections"]["oracle_k"] = list(
        serialized["selections"]["oracle_k"]
    )
    serialized["selections"]["oracle_k"][0] = "changed-after-outcome"
    violations = audit_stage1_selection_plan(serialized, expected)
    assert violations == (
        "plan: oracle_k selected videos differ from the frozen plan",
    )


def test_mixed_counts_must_represent_every_role() -> None:
    with pytest.raises(ValueError, match="mixed must contain"):
        audit_stage1_pool_manifest(
            _pool(),
            k=3,
            mixed_counts={"relevant": 2, "irrelevant": 1, "misleading": 0},
            minimum_distinct_shifts=2,
        )
