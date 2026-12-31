from __future__ import annotations

from metattt.evaluation.stage1_selection import build_stage1_selection_plan
import torch

from metattt.data import PhaseVideoCollator, PhaseWindowConfig
from metattt.evaluation.stage1_source_bridge import (
    build_stage1_condition_batches,
    prepare_stage1_source_condition,
)
from metattt.memory import PhaseManifest, PhaseSpan, VideoRecord


def _pool() -> dict:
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
    return {
        "schema_version": 1,
        "pool_id": "pool",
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
            "shift-a": ["shift-a-validation"],
            "shift-b": ["shift-b-validation"],
        },
        "labels": labels,
    }


def _manifest() -> PhaseManifest:
    ids = [row["video_id"] for row in _pool()["labels"]]
    ids.extend(("shift-a-validation", "shift-b-validation"))
    return PhaseManifest(
        VideoRecord(
            video_id=video_id,
            video_path=f"/{video_id}",
            num_frames=8,
            fps=20.0,
            instruction="pick object",
            phase_spans=(PhaseSpan("contact", 2, 5),),
        )
        for video_id in ids
    )


def _plan():
    return build_stage1_selection_plan(
        _pool(),
        shift_id="shift-a",
        k=3,
        random_seed=5,
        mixed_counts={"relevant": 1, "irrelevant": 1, "misleading": 1},
        minimum_distinct_shifts=2,
    )


def test_all_data_uses_full_adaptation_pool_but_not_validation_video() -> None:
    prepared = prepare_stage1_source_condition(
        _manifest(), _plan(), "all_data", phase_name="contact"
    )
    assert prepared.adapts
    assert prepared.source_budget_protocol == "full_pool"
    assert len(prepared.train_selections) == 9
    assert [item.video_id for item in prepared.validation_selections] == [
        "shift-a-validation"
    ]
    assert "shift-a-validation" not in {
        item.video_id for item in prepared.train_selections
    }


def test_oracle_and_random_are_source_video_k_controls() -> None:
    oracle = prepare_stage1_source_condition(
        _manifest(), _plan(), "oracle_k", phase_name="contact"
    )
    random_k = prepare_stage1_source_condition(
        _manifest(), _plan(), "random_k", phase_name="contact"
    )
    assert len(oracle.train_selections) == len(random_k.train_selections) == 3
    assert all("-relevant-" in item.video_id for item in oracle.train_selections)
    assert oracle.train_selections != random_k.train_selections
    assert oracle.validation_selections == random_k.validation_selections


def test_no_ttt_has_no_training_data_or_update() -> None:
    prepared = prepare_stage1_source_condition(
        _manifest(), _plan(), "no_ttt", phase_name="contact"
    )
    assert not prepared.adapts
    assert prepared.source_budget_protocol == "none"
    assert prepared.train_selections == ()
    assert prepared.validation_selections


def test_batches_change_only_source_videos_and_keep_correct_phase_masks() -> None:
    def decoder(_path: str, indices: tuple[int, ...]) -> torch.Tensor:
        return torch.zeros((2, len(indices), 3, 2, 2), dtype=torch.uint8)

    common = {
        "phase_name": "contact",
        "decoder": decoder,
        "window_config": PhaseWindowConfig(
            num_frames=8, pre_context_frames=2, post_context_frames=2
        ),
        "collator": PhaseVideoCollator(tubelet_size=2),
    }
    oracle = build_stage1_condition_batches(
        _manifest(), _plan(), "oracle_k", **common
    )
    irrelevant = build_stage1_condition_batches(
        _manifest(), _plan(), "irrelevant_k", **common
    )
    no_ttt = build_stage1_condition_batches(
        _manifest(), _plan(), "no_ttt", **common
    )
    assert oracle.train_batch is not None and irrelevant.train_batch is not None
    assert oracle.train_batch.video_id != irrelevant.train_batch.video_id
    assert torch.equal(
        oracle.train_batch.phase_token_mask,
        irrelevant.train_batch.phase_token_mask,
    )
    assert oracle.validation_batch.video_id == irrelevant.validation_batch.video_id
    assert no_ttt.train_batch is None
    assert no_ttt.validation_batch.video_id == oracle.validation_batch.video_id
