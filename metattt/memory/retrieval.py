"""Deterministic two-level retrieval over a phase-indexed video bank."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, Sequence

import torch
from torch import Tensor

from metattt.memory.phase_manifest import PhaseManifest, PhaseSpan, VideoRecord
from metattt.schemas import FailureContext


def _labels(values: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of strings, not one string")
    raw = tuple(values)
    if any(not isinstance(value, str) or not value.strip() for value in raw):
        raise ValueError(f"{name} must contain non-empty strings")
    normalized = tuple(dict.fromkeys(value.strip().casefold() for value in raw))
    return normalized


def _vector(value: Tensor | Sequence[float], name: str) -> Tensor:
    result = torch.as_tensor(value, dtype=torch.float32).detach().cpu().clone()
    if result.ndim != 1 or result.numel() == 0:
        raise ValueError(f"{name} must be a non-empty 1D vector")
    if not torch.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    norm = result.norm()
    if float(norm) == 0:
        raise ValueError(f"{name} must have non-zero norm")
    # Avoid perturbing already-normalized float32 vectors. Besides making the
    # constructor idempotent, this keeps the byte-level entry fingerprint
    # stable across the integrity-checked cache save/load round trip.
    if not torch.isclose(
        norm,
        torch.ones((), dtype=norm.dtype),
        rtol=1e-6,
        atol=1e-7,
    ):
        result = result / norm
    return result


def _jaccard(query: tuple[str, ...], candidate: tuple[str, ...]) -> float:
    if not query or not candidate:
        return 0.0
    query_set = set(query)
    candidate_set = set(candidate)
    return len(query_set & candidate_set) / len(query_set | candidate_set)


def _cosine(left: Tensor, right: Tensor) -> float:
    if left.shape != right.shape:
        raise ValueError(
            f"embedding dimension mismatch: query={left.numel()}, candidate={right.numel()}"
        )
    return float(torch.dot(left, right))


@dataclass(frozen=True, slots=True)
class PhaseEmbeddingEntry:
    """One phase occurrence and its precomputed retrieval representations."""

    video_id: str
    phase_name: str
    span_index: int
    visual_embedding: Tensor
    semantic_embedding: Tensor | None = None
    failure_types: tuple[str, ...] = ()
    capability_labels: tuple[str, ...] = ()
    domain_labels: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.video_id, str) or not self.video_id:
            raise ValueError("video_id must be a non-empty string")
        if not isinstance(self.phase_name, str) or not self.phase_name:
            raise ValueError("phase_name must be a non-empty string")
        if not isinstance(self.span_index, int) or isinstance(self.span_index, bool):
            raise ValueError("span_index must be an integer")
        if self.span_index < 0:
            raise ValueError("span_index must be non-negative")
        object.__setattr__(
            self, "visual_embedding", _vector(self.visual_embedding, "visual_embedding")
        )
        if self.semantic_embedding is not None:
            object.__setattr__(
                self,
                "semantic_embedding",
                _vector(self.semantic_embedding, "semantic_embedding"),
            )
        object.__setattr__(
            self, "failure_types", _labels(self.failure_types, "failure_types")
        )
        object.__setattr__(
            self,
            "capability_labels",
            _labels(self.capability_labels, "capability_labels"),
        )
        object.__setattr__(
            self, "domain_labels", _labels(self.domain_labels, "domain_labels")
        )
        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")


@dataclass(frozen=True, slots=True)
class PhaseRetrievalQuery:
    """Failure-conditioned query for video selection and within-video spans."""

    phase_name: str
    visual_embedding: Tensor
    semantic_embedding: Tensor | None = None
    object_labels: tuple[str, ...] = ()
    action_labels: tuple[str, ...] = ()
    failure_types: tuple[str, ...] = ()
    capability_labels: tuple[str, ...] = ()
    domain_labels: tuple[str, ...] = ()
    allowed_sources: tuple[str, ...] = ()
    allowed_viewpoints: tuple[str, ...] = ()
    allowed_license_tags: tuple[str, ...] = ()
    excluded_video_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.phase_name, str) or not self.phase_name:
            raise ValueError("phase_name must be a non-empty string")
        object.__setattr__(
            self, "visual_embedding", _vector(self.visual_embedding, "visual_embedding")
        )
        if self.semantic_embedding is not None:
            object.__setattr__(
                self,
                "semantic_embedding",
                _vector(self.semantic_embedding, "semantic_embedding"),
            )
        for name in (
            "object_labels",
            "action_labels",
            "failure_types",
            "capability_labels",
            "domain_labels",
            "allowed_sources",
            "allowed_viewpoints",
            "allowed_license_tags",
            "excluded_video_ids",
        ):
            object.__setattr__(self, name, _labels(getattr(self, name), name))


def phase_query_from_failure_context(
    failure: FailureContext,
    *,
    phase_name: str,
    visual_embedding: Tensor | Sequence[float],
    semantic_embedding: Tensor | Sequence[float] | None = None,
    capability_labels: Sequence[str] = (),
    domain_labels: Sequence[str] = (),
    allowed_sources: Sequence[str] = (),
    allowed_viewpoints: Sequence[str] = (),
    allowed_license_tags: Sequence[str] = (),
    excluded_video_ids: Sequence[str] = (),
) -> PhaseRetrievalQuery:
    """Translate diagnosed rollout evidence into the phase-index query."""

    if not isinstance(failure, FailureContext):
        raise TypeError("failure must be a FailureContext")
    return PhaseRetrievalQuery(
        phase_name=phase_name,
        visual_embedding=visual_embedding,
        semantic_embedding=semantic_embedding,
        object_labels=failure.object_labels,
        action_labels=failure.action_semantics,
        failure_types=(failure.failure_type,),
        capability_labels=tuple(capability_labels),
        domain_labels=tuple(domain_labels),
        allowed_sources=tuple(allowed_sources),
        allowed_viewpoints=tuple(allowed_viewpoints),
        allowed_license_tags=tuple(allowed_license_tags),
        excluded_video_ids=tuple(excluded_video_ids),
    )


@dataclass(frozen=True, slots=True)
class RetrievalWeights:
    visual: float = 1.0
    semantic: float = 0.25
    object: float = 0.25
    action: float = 0.25
    phase_confidence: float = 0.20
    failure: float = 0.20
    capability: float = 0.20
    quality: float = 0.10
    domain_penalty: float = 0.20

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"retrieval weight {name} must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class PhaseRetrievalConfig:
    top_k: int = 4
    min_quality: float = 0.0
    min_phase_confidence: float = 0.0
    require_object_overlap: bool = False
    require_action_overlap: bool = False
    diversity_weight: float = 0.0
    diversity_fields: tuple[str, ...] = ("scene_id", "subject_id")
    max_per_group: int = 1
    visual_candidate_pool_size: int | None = None
    missing_phase: Literal["empty", "error"] = "empty"
    weights: RetrievalWeights = RetrievalWeights()

    def __post_init__(self) -> None:
        if not isinstance(self.top_k, int) or self.top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        for name in ("min_quality", "min_phase_confidence"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if not math.isfinite(self.diversity_weight) or self.diversity_weight < 0:
            raise ValueError("diversity_weight must be finite and non-negative")
        object.__setattr__(
            self,
            "diversity_fields",
            _labels(self.diversity_fields, "diversity_fields"),
        )
        if not isinstance(self.max_per_group, int) or self.max_per_group <= 0:
            raise ValueError("max_per_group must be a positive integer")
        if self.visual_candidate_pool_size is not None and (
            not isinstance(self.visual_candidate_pool_size, int)
            or isinstance(self.visual_candidate_pool_size, bool)
            or self.visual_candidate_pool_size <= 0
        ):
            raise ValueError("visual_candidate_pool_size must be a positive integer")
        if self.missing_phase not in ("empty", "error"):
            raise ValueError("missing_phase must be 'empty' or 'error'")


@dataclass(frozen=True, slots=True)
class RetrievalScore:
    visual: float
    semantic: float
    object: float
    action: float
    phase_confidence: float
    failure: float
    capability: float
    quality: float
    domain_penalty: float
    total: float


@dataclass(frozen=True, slots=True)
class RetrievedPhaseSpan:
    """Serializable result consumed by the existing phase-video dataloader."""

    video_id: str
    phase_name: str
    span_index: int
    retrieval_score: float
    selection_score: float
    score: RetrievalScore

    def as_selection_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "phase_name": self.phase_name,
            "span_index": self.span_index,
            "retrieval_score": self.retrieval_score,
            "selection_score": self.selection_score,
            "score_components": {
                name: getattr(self.score, name)
                for name in self.score.__dataclass_fields__
            },
        }


@dataclass(frozen=True, slots=True)
class _ScoredCandidate:
    entry: PhaseEmbeddingEntry
    video: VideoRecord
    span: PhaseSpan
    score: RetrievalScore


class PhaseCandidateBackend(Protocol):
    """Optional visual candidate generator, normally backed by FAISS."""

    @property
    def entry_keys(self) -> tuple[tuple[str, str, int], ...]: ...

    def search_entry_indices(
        self,
        phase_name: str,
        visual_embedding: Tensor | Sequence[float],
        k: int,
    ) -> tuple[int, ...]: ...


class PhaseEmbeddingIndex:
    """Exact deterministic index used before adding an optional FAISS backend."""

    def __init__(
        self,
        manifest: PhaseManifest,
        entries: Sequence[PhaseEmbeddingEntry],
        candidate_backend: PhaseCandidateBackend | None = None,
    ) -> None:
        self.manifest = manifest
        self.entries = tuple(entries)
        if not self.entries:
            raise ValueError("phase embedding index requires at least one entry")
        keys: set[tuple[str, str, int]] = set()
        visual_dimension: int | None = None
        semantic_dimension: int | None = None
        for entry in self.entries:
            if not isinstance(entry, PhaseEmbeddingEntry):
                raise ValueError("index entries must be PhaseEmbeddingEntry records")
            video = manifest[entry.video_id]
            spans = video.spans_for(entry.phase_name)
            if entry.span_index >= len(spans):
                raise ValueError(
                    f"span_index {entry.span_index} is invalid for "
                    f"{entry.video_id}/{entry.phase_name}"
                )
            key = (entry.video_id, entry.phase_name, entry.span_index)
            if key in keys:
                raise ValueError(f"duplicate phase embedding entry: {key}")
            keys.add(key)
            visual_dimension = self._check_dimension(
                visual_dimension, entry.visual_embedding, "visual"
            )
            if entry.semantic_embedding is not None:
                semantic_dimension = self._check_dimension(
                    semantic_dimension, entry.semantic_embedding, "semantic"
                )
        self.visual_dimension = visual_dimension
        self.semantic_dimension = semantic_dimension
        self.candidate_backend = candidate_backend
        if candidate_backend is not None:
            expected_keys = tuple(
                (entry.video_id, entry.phase_name, entry.span_index)
                for entry in self.entries
            )
            if tuple(candidate_backend.entry_keys) != expected_keys:
                raise ValueError("candidate backend entries do not match index entries")

    def with_candidate_backend(
        self, candidate_backend: PhaseCandidateBackend
    ) -> "PhaseEmbeddingIndex":
        """Return an equivalent index with an explicitly bound accelerator."""

        return PhaseEmbeddingIndex(self.manifest, self.entries, candidate_backend)

    @classmethod
    def from_embedding_stores(
        cls,
        manifest: PhaseManifest,
        visual_embeddings: Mapping[str, Tensor | Sequence[float]],
        semantic_embeddings: Mapping[str, Tensor | Sequence[float]] | None = None,
        *,
        require_phase_specific: bool = True,
    ) -> "PhaseEmbeddingIndex":
        """Build the phase index from manifest embedding identifiers.

        Phase-specific identifiers live in ``PhaseSpan.metadata``.  Setting
        ``require_phase_specific=False`` permits the video's coarse embedding
        as an explicit fallback, useful for the required video-only retrieval
        baseline but not for the primary phase-level method.
        """

        if not isinstance(visual_embeddings, Mapping):
            raise ValueError("visual_embeddings must be a mapping")
        if semantic_embeddings is not None and not isinstance(
            semantic_embeddings, Mapping
        ):
            raise ValueError("semantic_embeddings must be a mapping when provided")

        entries: list[PhaseEmbeddingEntry] = []
        for video in manifest:
            phase_counts: dict[str, int] = {}
            for span in video.phase_spans:
                span_index = phase_counts.get(span.phase_name, 0)
                phase_counts[span.phase_name] = span_index + 1
                visual_id = span.metadata.get("visual_embedding_id")
                scope = "phase"
                if visual_id is None and not require_phase_specific:
                    visual_id = video.visual_embedding_id
                    scope = "video"
                if not isinstance(visual_id, str) or not visual_id:
                    raise ValueError(
                        f"missing phase visual_embedding_id for "
                        f"{video.video_id}/{span.phase_name}/{span_index}"
                    )
                if visual_id not in visual_embeddings:
                    raise KeyError(f"visual embedding {visual_id!r} is not in the store")

                semantic_id = span.metadata.get("semantic_embedding_id")
                if semantic_id is None and not require_phase_specific:
                    semantic_id = video.semantic_embedding_id
                semantic_vector = None
                if semantic_id is not None:
                    if not isinstance(semantic_id, str) or not semantic_id:
                        raise ValueError("semantic_embedding_id must be a non-empty string")
                    if semantic_embeddings is None or semantic_id not in semantic_embeddings:
                        raise KeyError(
                            f"semantic embedding {semantic_id!r} is not in the store"
                        )
                    semantic_vector = semantic_embeddings[semantic_id]

                metadata = dict(video.metadata)
                metadata.update(span.metadata)
                metadata["embedding_scope"] = scope
                metadata["visual_embedding_id"] = visual_id
                if semantic_id is not None:
                    metadata["semantic_embedding_id"] = semantic_id
                entries.append(
                    PhaseEmbeddingEntry(
                        video_id=video.video_id,
                        phase_name=span.phase_name,
                        span_index=span_index,
                        visual_embedding=visual_embeddings[visual_id],
                        semantic_embedding=semantic_vector,
                        failure_types=tuple(metadata.get("failure_types", ())),
                        capability_labels=tuple(
                            metadata.get("capability_labels", ())
                        ),
                        domain_labels=tuple(metadata.get("domain_labels", ())),
                        metadata=metadata,
                    )
                )
        return cls(manifest, entries)

    @staticmethod
    def _check_dimension(current: int | None, vector: Tensor, name: str) -> int:
        dimension = vector.numel()
        if current is not None and current != dimension:
            raise ValueError(f"all {name} embeddings must have the same dimension")
        return dimension

    def _passes_filters(
        self,
        entry: PhaseEmbeddingEntry,
        video: VideoRecord,
        span: PhaseSpan,
        query: PhaseRetrievalQuery,
        config: PhaseRetrievalConfig,
    ) -> bool:
        if entry.phase_name != query.phase_name:
            return False
        if video.video_id.casefold() in query.excluded_video_ids:
            return False
        if video.quality_score < config.min_quality:
            return False
        if span.confidence < config.min_phase_confidence:
            return False
        if query.allowed_sources and video.source.casefold() not in query.allowed_sources:
            return False
        if query.allowed_viewpoints and video.viewpoint.casefold() not in query.allowed_viewpoints:
            return False
        if query.allowed_license_tags and video.license_tag.casefold() not in query.allowed_license_tags:
            return False
        video_objects = _labels(video.object_labels, "object_labels")
        video_actions = _labels(video.action_labels, "action_labels")
        if config.require_object_overlap and not set(query.object_labels) & set(video_objects):
            return False
        if config.require_action_overlap and not set(query.action_labels) & set(video_actions):
            return False
        return True

    @staticmethod
    def _score(
        entry: PhaseEmbeddingEntry,
        video: VideoRecord,
        span: PhaseSpan,
        query: PhaseRetrievalQuery,
        weights: RetrievalWeights,
    ) -> RetrievalScore:
        visual = _cosine(query.visual_embedding, entry.visual_embedding)
        semantic = 0.0
        if query.semantic_embedding is not None and entry.semantic_embedding is not None:
            semantic = _cosine(query.semantic_embedding, entry.semantic_embedding)
        object_score = _jaccard(
            query.object_labels, _labels(video.object_labels, "object_labels")
        )
        action_score = _jaccard(
            query.action_labels, _labels(video.action_labels, "action_labels")
        )
        failure = _jaccard(query.failure_types, entry.failure_types)
        capability = _jaccard(query.capability_labels, entry.capability_labels)
        domain_penalty = 0.0
        if query.domain_labels and entry.domain_labels:
            domain_penalty = 1.0 - _jaccard(query.domain_labels, entry.domain_labels)
        total = (
            weights.visual * visual
            + weights.semantic * semantic
            + weights.object * object_score
            + weights.action * action_score
            + weights.phase_confidence * span.confidence
            + weights.failure * failure
            + weights.capability * capability
            + weights.quality * video.quality_score
            - weights.domain_penalty * domain_penalty
        )
        return RetrievalScore(
            visual=visual,
            semantic=semantic,
            object=object_score,
            action=action_score,
            phase_confidence=span.confidence,
            failure=failure,
            capability=capability,
            quality=video.quality_score,
            domain_penalty=domain_penalty,
            total=total,
        )

    @staticmethod
    def _group_keys(
        candidate: _ScoredCandidate,
        fields: tuple[str, ...],
    ) -> tuple[tuple[str, str], ...]:
        keys = []
        for field_name in fields:
            value = candidate.entry.metadata.get(field_name)
            if value is None:
                value = candidate.video.metadata.get(field_name)
            if value is not None:
                keys.append((field_name, str(value)))
        return tuple(keys)

    def search(
        self,
        query: PhaseRetrievalQuery,
        config: PhaseRetrievalConfig = PhaseRetrievalConfig(),
    ) -> tuple[RetrievedPhaseSpan, ...]:
        """Select videos first, then return one matching span from each video."""

        if query.visual_embedding.numel() != self.visual_dimension:
            raise ValueError(
                f"query visual embedding has dimension {query.visual_embedding.numel()}, "
                f"expected {self.visual_dimension}"
            )
        if query.semantic_embedding is not None and self.semantic_dimension is not None:
            if query.semantic_embedding.numel() != self.semantic_dimension:
                raise ValueError(
                    f"query semantic embedding has dimension {query.semantic_embedding.numel()}, "
                    f"expected {self.semantic_dimension}"
                )

        entry_indices: Sequence[int] = range(len(self.entries))
        if config.visual_candidate_pool_size is not None:
            if self.candidate_backend is None:
                raise ValueError(
                    "visual_candidate_pool_size requires a candidate backend"
                )
            entry_indices = self.candidate_backend.search_entry_indices(
                query.phase_name,
                query.visual_embedding,
                config.visual_candidate_pool_size,
            )
            if len(set(entry_indices)) != len(entry_indices) or any(
                index < 0 or index >= len(self.entries) for index in entry_indices
            ):
                raise RuntimeError("candidate backend returned invalid entry indices")

        scored: list[_ScoredCandidate] = []
        for entry_index in entry_indices:
            entry = self.entries[entry_index]
            video = self.manifest[entry.video_id]
            span = video.spans_for(entry.phase_name)[entry.span_index]
            if not self._passes_filters(entry, video, span, query, config):
                continue
            scored.append(
                _ScoredCandidate(
                    entry=entry,
                    video=video,
                    span=span,
                    score=self._score(entry, video, span, query, config.weights),
                )
            )

        # The method is video-level Top-K followed by within-video selection.
        # Multiple occurrences are collapsed to the best deterministic span.
        best_by_video: dict[str, _ScoredCandidate] = {}
        for candidate in sorted(
            scored,
            key=lambda item: (
                -item.score.total,
                item.entry.video_id,
                item.entry.span_index,
            ),
        ):
            best_by_video.setdefault(candidate.entry.video_id, candidate)
        candidates = tuple(best_by_video.values())

        if not candidates:
            if config.missing_phase == "error":
                raise LookupError(
                    f"no eligible videos contain phase {query.phase_name!r}"
                )
            return ()

        selected: list[tuple[_ScoredCandidate, float]] = []
        group_counts: dict[tuple[str, str], int] = {}
        remaining = list(candidates)
        while remaining and len(selected) < config.top_k:
            ranked: list[tuple[float, _ScoredCandidate]] = []
            for candidate in remaining:
                similarity = 0.0
                if selected:
                    similarity = max(
                        _cosine(
                            candidate.entry.visual_embedding,
                            chosen.entry.visual_embedding,
                        )
                        for chosen, _score in selected
                    )
                selection_score = (
                    candidate.score.total
                    - config.diversity_weight * max(0.0, similarity)
                )
                ranked.append((selection_score, candidate))
            ranked.sort(
                key=lambda item: (
                    -item[0],
                    -item[1].score.total,
                    item[1].entry.video_id,
                    item[1].entry.span_index,
                )
            )

            chosen = None
            chosen_score = 0.0
            for selection_score, candidate in ranked:
                group_keys = self._group_keys(candidate, config.diversity_fields)
                if any(
                    group_counts.get(key, 0) >= config.max_per_group
                    for key in group_keys
                ):
                    continue
                chosen = candidate
                chosen_score = selection_score
                for key in group_keys:
                    group_counts[key] = group_counts.get(key, 0) + 1
                break
            if chosen is None:
                break
            selected.append((chosen, chosen_score))
            remaining.remove(chosen)

        return tuple(
            RetrievedPhaseSpan(
                video_id=candidate.entry.video_id,
                phase_name=candidate.entry.phase_name,
                span_index=candidate.entry.span_index,
                retrieval_score=candidate.score.total,
                selection_score=selection_score,
                score=candidate.score,
            )
            for candidate, selection_score in selected
        )


def save_phase_retrieval_results(
    path: str | Path,
    results: Sequence[RetrievedPhaseSpan],
) -> None:
    """Write results in the selection format consumed by the phase dataloader."""

    if not results:
        raise ValueError("cannot save an empty phase retrieval result")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(
            {"selections": [result.as_selection_dict() for result in results]},
            stream,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")
