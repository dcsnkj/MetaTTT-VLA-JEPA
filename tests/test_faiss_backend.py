from pathlib import Path

import numpy as np
import pytest
import torch

from metattt.memory import (
    FaissPhaseCandidateIndex,
    PhaseEmbeddingEntry,
    PhaseEmbeddingIndex,
    PhaseManifest,
    PhaseRetrievalConfig,
    PhaseRetrievalQuery,
    PhaseSpan,
    VideoRecord,
)


class _FakeFlatIndex:
    def __init__(self, dimension: int) -> None:
        self.d = dimension
        self.vectors = np.empty((0, dimension), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return self.vectors.shape[0]

    def add(self, matrix) -> None:
        values = np.asarray(matrix, dtype=np.float32)
        assert values.ndim == 2 and values.shape[1] == self.d
        self.vectors = np.concatenate((self.vectors, values), axis=0)

    def search(self, query, k: int):
        scores = np.asarray(query, dtype=np.float32) @ self.vectors.T
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(scores, order, axis=1), order


class _FakeFaiss:
    saved = {}

    @staticmethod
    def IndexFlatIP(dimension: int):
        return _FakeFlatIndex(dimension)

    @classmethod
    def write_index(cls, index, path: str) -> None:
        path = str(Path(path))
        Path(path).write_bytes(b"fake-faiss")
        clone = _FakeFlatIndex(index.d)
        clone.add(index.vectors.copy())
        cls.saved[path] = clone

    @classmethod
    def read_index(cls, path: str):
        return cls.saved[str(Path(path))]


def _entry(video_id: str, phase: str, vector) -> PhaseEmbeddingEntry:
    return PhaseEmbeddingEntry(
        video_id=video_id,
        phase_name=phase,
        span_index=0,
        visual_embedding=torch.tensor(vector),
    )


def _video(video_id: str, phase: str) -> VideoRecord:
    return VideoRecord(
        video_id=video_id,
        video_path=f"{video_id}.mp4",
        num_frames=8,
        fps=30.0,
        instruction="grasp cup",
        phase_spans=(PhaseSpan(phase, 2, 4),),
        object_labels=("cup",),
        action_labels=("grasp",),
    )


def test_faiss_backend_is_phase_separated_and_persistent(tmp_path) -> None:
    entries = (
        _entry("contact-best", "contact", [1.0, 0.0]),
        _entry("contact-next", "contact", [0.8, 0.2]),
        _entry("release", "release", [1.0, 0.0]),
    )
    backend = FaissPhaseCandidateIndex(entries, faiss_module=_FakeFaiss)

    hits = backend.search("contact", [1.0, 0.0], 3)
    backend.save(tmp_path / "faiss")
    restored = FaissPhaseCandidateIndex.load(
        tmp_path / "faiss", entries, faiss_module=_FakeFaiss
    )

    assert [hit.entry_index for hit in hits] == [0, 1]
    assert restored.search_entry_indices("contact", [1.0, 0.0], 1) == (0,)
    assert restored.search("missing", [1.0, 0.0], 1) == ()


def test_faiss_backend_rejects_cache_for_different_entries(tmp_path) -> None:
    entries = (_entry("v1", "contact", [1.0, 0.0]),)
    backend = FaissPhaseCandidateIndex(entries, faiss_module=_FakeFaiss)
    backend.save(tmp_path / "faiss")
    changed = (_entry("v1", "contact", [0.0, 1.0]),)

    with pytest.raises(ValueError, match="does not match"):
        FaissPhaseCandidateIndex.load(
            tmp_path / "faiss", changed, faiss_module=_FakeFaiss
        )


def test_composite_retrieval_can_use_explicit_faiss_candidate_pool() -> None:
    entries = (
        _entry("visual-best", "contact", [1.0, 0.0]),
        _entry("semantic-best", "contact", [0.7, 0.3]),
    )
    manifest = PhaseManifest(
        [_video("visual-best", "contact"), _video("semantic-best", "contact")]
    )
    backend = FaissPhaseCandidateIndex(entries, faiss_module=_FakeFaiss)
    index = PhaseEmbeddingIndex(manifest, entries).with_candidate_backend(backend)
    query = PhaseRetrievalQuery(
        phase_name="contact",
        visual_embedding=torch.tensor([1.0, 0.0]),
        object_labels=("cup",),
        action_labels=("grasp",),
    )

    results = index.search(
        query,
        PhaseRetrievalConfig(top_k=2, visual_candidate_pool_size=1),
    )

    assert [result.video_id for result in results] == ["visual-best"]


def test_candidate_pool_requires_a_bound_backend() -> None:
    entries = (_entry("v1", "contact", [1.0, 0.0]),)
    index = PhaseEmbeddingIndex(
        PhaseManifest([_video("v1", "contact")]), entries
    )
    query = PhaseRetrievalQuery("contact", torch.tensor([1.0, 0.0]))
    with pytest.raises(ValueError, match="requires a candidate backend"):
        index.search(query, PhaseRetrievalConfig(visual_candidate_pool_size=4))


def test_bound_backend_must_match_exact_entry_order() -> None:
    entries = (
        _entry("v1", "contact", [1.0, 0.0]),
        _entry("v2", "contact", [0.0, 1.0]),
    )
    backend = FaissPhaseCandidateIndex(entries[::-1], faiss_module=_FakeFaiss)
    manifest = PhaseManifest([_video("v1", "contact"), _video("v2", "contact")])
    with pytest.raises(ValueError, match="do not match"):
        PhaseEmbeddingIndex(manifest, entries, backend)
