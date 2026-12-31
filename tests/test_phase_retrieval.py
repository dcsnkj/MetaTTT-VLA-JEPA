import pytest
import torch

from metattt.data import load_phase_selections
from metattt.evaluation import (
    RetrievalGroundTruth,
    evaluate_retrieval,
)
from metattt.memory import (
    PhaseEmbeddingEntry,
    PhaseEmbeddingIndex,
    PhaseManifest,
    PhaseRetrievalConfig,
    PhaseRetrievalQuery,
    PhaseSpan,
    RetrievalWeights,
    VideoRecord,
    phase_query_from_failure_context,
    save_phase_retrieval_results,
)
from metattt.schemas import FailureContext


def _video(
    video_id: str,
    *,
    objects=("cup",),
    actions=("grasp",),
    source="human",
    viewpoint="ego",
    quality=0.9,
    license_tag="research",
    scene=None,
    contact_confidences=(0.9,),
):
    spans = tuple(
        PhaseSpan("contact", 2 + index * 4, 4 + index * 4, confidence)
        for index, confidence in enumerate(contact_confidences)
    ) + (PhaseSpan("release", 12, 14, 0.95),)
    return VideoRecord(
        video_id=video_id,
        video_path=f"{video_id}.mp4",
        num_frames=16,
        fps=30.0,
        instruction="grasp the cup",
        phase_spans=spans,
        source=source,
        viewpoint=viewpoint,
        object_labels=objects,
        action_labels=actions,
        quality_score=quality,
        license_tag=license_tag,
        metadata={"scene_id": video_id if scene is None else scene},
    )


def _entry(
    video_id: str,
    embedding,
    *,
    phase="contact",
    span_index=0,
    failures=("slip",),
    capabilities=("stable-contact",),
    domains=("tabletop",),
    scene=None,
):
    metadata = {} if scene is None else {"scene_id": scene}
    return PhaseEmbeddingEntry(
        video_id=video_id,
        phase_name=phase,
        span_index=span_index,
        visual_embedding=torch.tensor(embedding),
        semantic_embedding=torch.tensor(embedding),
        failure_types=failures,
        capability_labels=capabilities,
        domain_labels=domains,
        metadata=metadata,
    )


def _query(**overrides):
    values = dict(
        phase_name="contact",
        visual_embedding=torch.tensor([1.0, 0.0]),
        semantic_embedding=torch.tensor([1.0, 0.0]),
        object_labels=("cup",),
        action_labels=("grasp",),
        failure_types=("slip",),
        capability_labels=("stable-contact",),
        domain_labels=("tabletop",),
    )
    values.update(overrides)
    return PhaseRetrievalQuery(**values)


def test_two_level_search_filters_phase_and_deduplicates_video() -> None:
    manifest = PhaseManifest(
        [
            _video("v1", contact_confidences=(0.95, 0.60)),
            _video("v2", quality=0.85),
        ]
    )
    index = PhaseEmbeddingIndex(
        manifest,
        [
            _entry("v1", [1.0, 0.0], span_index=0),
            _entry("v1", [1.0, 0.0], span_index=1),
            _entry("v1", [1.0, 0.0], phase="release"),
            _entry("v2", [0.8, 0.2]),
        ],
    )

    results = index.search(_query(), PhaseRetrievalConfig(top_k=4))

    assert [result.video_id for result in results] == ["v1", "v2"]
    assert all(result.phase_name == "contact" for result in results)
    assert results[0].span_index == 0


def test_failure_object_and_action_scores_break_visual_tie() -> None:
    manifest = PhaseManifest(
        [
            _video("relevant"),
            _video("misleading", objects=("drawer",), actions=("push",)),
        ]
    )
    index = PhaseEmbeddingIndex(
        manifest,
        [
            _entry("relevant", [1.0, 0.0]),
            _entry(
                "misleading",
                [1.0, 0.0],
                failures=("occlusion",),
                capabilities=("visual-search",),
            ),
        ],
    )

    results = index.search(_query(), PhaseRetrievalConfig(top_k=2))

    assert [result.video_id for result in results] == ["relevant", "misleading"]
    assert results[0].score.visual == pytest.approx(results[1].score.visual)
    assert results[0].score.failure == 1.0
    assert results[1].score.failure == 0.0
    assert results[0].retrieval_score > results[1].retrieval_score


def test_failure_context_maps_to_phase_conditioned_query() -> None:
    failure = FailureContext(
        episode_id="episode-1",
        instruction="grasp the cup",
        recent_observations=torch.zeros(3, 2),
        phase_distribution=torch.tensor([0.1, 0.9]),
        failure_type="slip",
        risk_score=0.8,
        object_labels=("Cup",),
        action_semantics=("Grasp",),
    )

    query = phase_query_from_failure_context(
        failure,
        phase_name="contact",
        visual_embedding=[1.0, 0.0],
        capability_labels=("stable-contact",),
    )

    assert query.phase_name == "contact"
    assert query.object_labels == ("cup",)
    assert query.action_labels == ("grasp",)
    assert query.failure_types == ("slip",)


def test_hard_filters_exclude_low_quality_wrong_source_and_license() -> None:
    manifest = PhaseManifest(
        [
            _video("keep", source="human", license_tag="research", quality=0.95),
            _video("low", source="human", license_tag="research", quality=0.2),
            _video("robot", source="robot", license_tag="research", quality=0.95),
            _video("restricted", source="human", license_tag="private", quality=0.95),
        ]
    )
    index = PhaseEmbeddingIndex(
        manifest,
        [_entry(video.video_id, [1.0, 0.0]) for video in manifest],
    )
    query = _query(
        allowed_sources=("human",),
        allowed_viewpoints=("ego",),
        allowed_license_tags=("research",),
        excluded_video_ids=("not-present",),
    )
    config = PhaseRetrievalConfig(
        top_k=4,
        min_quality=0.8,
        min_phase_confidence=0.8,
        require_object_overlap=True,
        require_action_overlap=True,
    )

    results = index.search(query, config)

    assert [result.video_id for result in results] == ["keep"]


def test_group_diversity_and_tie_breaking_are_deterministic() -> None:
    manifest = PhaseManifest(
        [
            _video("a-video", scene="same"),
            _video("b-video", scene="same"),
            _video("c-video", scene="different"),
        ]
    )
    entries = [
        _entry("b-video", [1.0, 0.0]),
        _entry("a-video", [1.0, 0.0]),
        _entry("c-video", [0.8, 0.2]),
    ]
    index = PhaseEmbeddingIndex(manifest, entries)
    config = PhaseRetrievalConfig(
        top_k=3,
        diversity_fields=("scene_id",),
        max_per_group=1,
    )

    first = index.search(_query(), config)
    second = index.search(_query(), config)

    assert [result.video_id for result in first] == ["a-video", "c-video"]
    assert first == second


@pytest.mark.parametrize("missing_phase", ["empty", "error"])
def test_missing_phase_behavior_is_explicit(missing_phase: str) -> None:
    manifest = PhaseManifest([_video("v1")])
    index = PhaseEmbeddingIndex(manifest, [_entry("v1", [1.0, 0.0])])
    query = _query(phase_name="manipulation")
    config = PhaseRetrievalConfig(missing_phase=missing_phase)

    if missing_phase == "error":
        with pytest.raises(LookupError, match="no eligible videos"):
            index.search(query, config)
    else:
        assert index.search(query, config) == ()


def test_index_rejects_duplicate_keys_and_dimension_mismatch() -> None:
    manifest = PhaseManifest([_video("v1"), _video("v2")])
    duplicate = _entry("v1", [1.0, 0.0])
    with pytest.raises(ValueError, match="duplicate phase embedding"):
        PhaseEmbeddingIndex(manifest, [duplicate, duplicate])
    with pytest.raises(ValueError, match="same dimension"):
        PhaseEmbeddingIndex(
            manifest,
            [duplicate, _entry("v2", [1.0, 0.0, 0.0])],
        )


def test_index_builds_from_phase_embedding_ids_without_video_fallback() -> None:
    manifest = PhaseManifest(
        [
            VideoRecord(
                video_id="v1",
                video_path="v1.mp4",
                num_frames=8,
                fps=30.0,
                instruction="grasp cup",
                phase_spans=(
                    PhaseSpan(
                        "contact",
                        2,
                        4,
                        metadata={
                            "visual_embedding_id": "v1-contact-visual",
                            "semantic_embedding_id": "v1-contact-semantic",
                            "failure_types": ["slip"],
                        },
                    ),
                ),
                visual_embedding_id="v1-coarse",
            )
        ]
    )
    index = PhaseEmbeddingIndex.from_embedding_stores(
        manifest,
        {"v1-contact-visual": [1.0, 0.0], "v1-coarse": [0.0, 1.0]},
        {"v1-contact-semantic": [1.0, 0.0]},
    )

    assert len(index.entries) == 1
    assert index.entries[0].metadata["embedding_scope"] == "phase"
    assert index.entries[0].failure_types == ("slip",)
    assert index.search(_query())[0].video_id == "v1"


def test_video_embedding_fallback_is_explicit_baseline_only() -> None:
    video = _video("v1")
    video = VideoRecord(
        video_id=video.video_id,
        video_path=video.video_path,
        num_frames=video.num_frames,
        fps=video.fps,
        instruction=video.instruction,
        phase_spans=video.phase_spans,
        object_labels=video.object_labels,
        action_labels=video.action_labels,
        visual_embedding_id="v1-coarse",
    )
    manifest = PhaseManifest([video])
    with pytest.raises(ValueError, match="missing phase visual_embedding_id"):
        PhaseEmbeddingIndex.from_embedding_stores(
            manifest, {"v1-coarse": [1.0, 0.0]}
        )

    baseline_index = PhaseEmbeddingIndex.from_embedding_stores(
        manifest,
        {"v1-coarse": [1.0, 0.0]},
        require_phase_specific=False,
    )
    assert all(
        entry.metadata["embedding_scope"] == "video"
        for entry in baseline_index.entries
    )


def test_results_round_trip_through_existing_dataloader_selection_format(tmp_path) -> None:
    manifest = PhaseManifest([_video("v1"), _video("v2")])
    index = PhaseEmbeddingIndex(
        manifest,
        [_entry("v1", [1.0, 0.0]), _entry("v2", [0.5, 0.5])],
    )
    results = index.search(_query(), PhaseRetrievalConfig(top_k=2))
    path = tmp_path / "selections.json"

    save_phase_retrieval_results(path, results)
    selections = load_phase_selections(path)

    assert [selection.video_id for selection in selections] == ["v1", "v2"]
    assert [selection.phase_name for selection in selections] == ["contact", "contact"]
    assert selections[0].retrieval_score == pytest.approx(results[0].retrieval_score)


def test_retrieval_metrics_distinguish_video_and_exact_phase_recall() -> None:
    manifest = PhaseManifest([_video("v1"), _video("v2")])
    index = PhaseEmbeddingIndex(
        manifest,
        [_entry("v1", [1.0, 0.0]), _entry("v2", [0.5, 0.5])],
    )
    results = index.search(_query(), PhaseRetrievalConfig(top_k=2))
    target = RetrievalGroundTruth(
        relevant_video_ids=frozenset({"v1", "v2"}),
        relevant_phase_spans=frozenset({("v1", "contact", 0)}),
    )

    metrics = evaluate_retrieval([results], [target], k=1)

    assert metrics.recall_at_k == pytest.approx(0.5)
    assert metrics.correct_phase_recall_at_k == pytest.approx(1.0)
    assert metrics.query_count == 1


def test_retrieval_weights_reject_negative_values() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        RetrievalWeights(visual=-1.0)
