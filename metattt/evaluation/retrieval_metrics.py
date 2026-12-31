"""Recall metrics for video-level and correct-phase retrieval."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from metattt.memory.retrieval import RetrievedPhaseSpan


@dataclass(frozen=True, slots=True)
class RetrievalGroundTruth:
    relevant_video_ids: frozenset[str]
    relevant_phase_spans: frozenset[tuple[str, str, int]]

    def __post_init__(self) -> None:
        if not self.relevant_video_ids:
            raise ValueError("relevant_video_ids must not be empty")
        if not self.relevant_phase_spans:
            raise ValueError("relevant_phase_spans must not be empty")


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    recall_at_k: float
    correct_phase_recall_at_k: float
    query_count: int
    k: int


def evaluate_retrieval(
    predictions: Sequence[Sequence[RetrievedPhaseSpan]],
    targets: Sequence[RetrievalGroundTruth],
    *,
    k: int,
) -> RetrievalMetrics:
    """Macro-average recall over queries with explicit phase-span relevance."""

    if not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    if len(predictions) != len(targets) or not targets:
        raise ValueError("predictions and targets must have the same non-zero length")

    video_recalls = []
    phase_recalls = []
    for results, target in zip(predictions, targets):
        top = tuple(results[:k])
        predicted_videos = {result.video_id for result in top}
        predicted_spans = {
            (result.video_id, result.phase_name, result.span_index) for result in top
        }
        video_recalls.append(
            len(predicted_videos & target.relevant_video_ids)
            / len(target.relevant_video_ids)
        )
        phase_recalls.append(
            len(predicted_spans & target.relevant_phase_spans)
            / len(target.relevant_phase_spans)
        )

    recall = sum(video_recalls) / len(video_recalls)
    phase_recall = sum(phase_recalls) / len(phase_recalls)
    if not math.isfinite(recall) or not math.isfinite(phase_recall):
        raise RuntimeError("retrieval metric calculation produced a non-finite value")
    return RetrievalMetrics(
        recall_at_k=recall,
        correct_phase_recall_at_k=phase_recall,
        query_count=len(targets),
        k=k,
    )
