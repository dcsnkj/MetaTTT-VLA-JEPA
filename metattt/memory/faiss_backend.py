"""Optional persistent FAISS candidate backend for phase-level retrieval."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

import torch
from torch import Tensor

from metattt.memory.embedding_encoder import phase_visual_entries_fingerprint
from metattt.memory.retrieval import PhaseEmbeddingEntry


def _load_faiss(module: ModuleType | Any | None = None) -> Any:
    if module is not None:
        return module
    try:
        import faiss  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError(
            "FAISS is optional and is not installed; use PhaseEmbeddingIndex for "
            "the exact backend or install FAISS in the project-owned environment"
        ) from error
    return faiss


@dataclass(frozen=True, slots=True)
class FaissSearchHit:
    entry_index: int
    visual_score: float


class FaissPhaseCandidateIndex:
    """One inner-product FAISS index per phase, bound to immutable entry order.

    This backend only generates a visual candidate pool. The existing
    ``PhaseEmbeddingIndex`` still applies object/action/failure scores, hard
    filters, per-video deduplication, and diversity selection.
    """

    _SCHEMA_VERSION = 1

    def __init__(
        self,
        entries: Sequence[PhaseEmbeddingEntry],
        *,
        faiss_module: ModuleType | Any | None = None,
    ) -> None:
        self._faiss = _load_faiss(faiss_module)
        self._entries = tuple(entries)
        if not self._entries:
            raise ValueError("FAISS phase index requires at least one entry")
        dimensions = {entry.visual_embedding.numel() for entry in self._entries}
        if len(dimensions) != 1:
            raise ValueError("all FAISS visual embeddings must have the same dimension")
        self.dimension = next(iter(dimensions))
        self._fingerprint = phase_visual_entries_fingerprint(self._entries)
        self._phase_indices: dict[str, Any] = {}
        self._phase_global_indices: dict[str, tuple[int, ...]] = {}
        by_phase: dict[str, list[int]] = {}
        for global_index, entry in enumerate(self._entries):
            by_phase.setdefault(entry.phase_name, []).append(global_index)
        for phase_name, global_indices in sorted(by_phase.items()):
            index = self._faiss.IndexFlatIP(self.dimension)
            matrix = torch.stack(
                [self._entries[item].visual_embedding for item in global_indices]
            ).to(dtype=torch.float32)
            index.add(matrix.contiguous().numpy())
            self._phase_indices[phase_name] = index
            self._phase_global_indices[phase_name] = tuple(global_indices)

    @property
    def entry_keys(self) -> tuple[tuple[str, str, int], ...]:
        return tuple(
            (entry.video_id, entry.phase_name, entry.span_index)
            for entry in self._entries
        )

    @property
    def entry_fingerprint(self) -> str:
        return self._fingerprint

    def search(
        self,
        phase_name: str,
        visual_embedding: Tensor | Sequence[float],
        k: int,
    ) -> tuple[FaissSearchHit, ...]:
        if not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        if phase_name not in self._phase_indices:
            return ()
        query = torch.as_tensor(visual_embedding, dtype=torch.float32).detach().cpu()
        if query.ndim != 1 or query.numel() != self.dimension:
            raise ValueError(
                f"FAISS query must be a 1D vector with dimension {self.dimension}"
            )
        if not torch.isfinite(query).all() or float(query.norm()) == 0:
            raise ValueError("FAISS query must be finite and have non-zero norm")
        query = query / query.norm()
        global_indices = self._phase_global_indices[phase_name]
        limit = min(k, len(global_indices))
        scores, local_indices = self._phase_indices[phase_name].search(
            query.contiguous().numpy()[None, :], limit
        )
        hits = []
        for score, local_index in zip(scores[0], local_indices[0]):
            local_index = int(local_index)
            if local_index < 0:
                continue
            hits.append(
                FaissSearchHit(
                    entry_index=global_indices[local_index],
                    visual_score=float(score),
                )
            )
        hits.sort(key=lambda item: (-item.visual_score, item.entry_index))
        return tuple(hits)

    def search_entry_indices(
        self,
        phase_name: str,
        visual_embedding: Tensor | Sequence[float],
        k: int,
    ) -> tuple[int, ...]:
        return tuple(
            hit.entry_index for hit in self.search(phase_name, visual_embedding, k)
        )

    def save(self, directory: str | Path) -> None:
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        phase_records = []
        for order, phase_name in enumerate(sorted(self._phase_indices)):
            suffix = hashlib.sha256(phase_name.encode("utf-8")).hexdigest()[:12]
            filename = f"phase_{order:04d}_{suffix}.faiss"
            self._faiss.write_index(
                self._phase_indices[phase_name], str(destination / filename)
            )
            phase_records.append(
                {
                    "phase_name": phase_name,
                    "filename": filename,
                    "global_indices": list(
                        self._phase_global_indices[phase_name]
                    ),
                }
            )
        metadata = {
            "schema_version": self._SCHEMA_VERSION,
            "dimension": self.dimension,
            "entry_fingerprint": self.entry_fingerprint,
            "entry_keys": [list(key) for key in self.entry_keys],
            "phases": phase_records,
        }
        with (destination / "metadata.json").open("w", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True)
            stream.write("\n")

    @classmethod
    def load(
        cls,
        directory: str | Path,
        entries: Sequence[PhaseEmbeddingEntry],
        *,
        faiss_module: ModuleType | Any | None = None,
    ) -> "FaissPhaseCandidateIndex":
        source = Path(directory)
        with (source / "metadata.json").open("r", encoding="utf-8") as stream:
            metadata = json.load(stream)
        records = tuple(entries)
        if metadata.get("schema_version") != cls._SCHEMA_VERSION:
            raise ValueError("unsupported FAISS phase-index schema version")
        expected_fingerprint = phase_visual_entries_fingerprint(records)
        if metadata.get("entry_fingerprint") != expected_fingerprint:
            raise ValueError("FAISS index does not match the supplied phase entries")
        expected_keys = [
            [entry.video_id, entry.phase_name, entry.span_index]
            for entry in records
        ]
        if metadata.get("entry_keys") != expected_keys:
            raise ValueError("FAISS entry keys or ordering do not match")

        instance = cls.__new__(cls)
        instance._faiss = _load_faiss(faiss_module)
        instance._entries = records
        instance.dimension = int(metadata["dimension"])
        instance._fingerprint = expected_fingerprint
        instance._phase_indices = {}
        instance._phase_global_indices = {}
        for phase_record in metadata.get("phases", []):
            phase_name = phase_record["phase_name"]
            global_indices = tuple(int(value) for value in phase_record["global_indices"])
            if any(value < 0 or value >= len(records) for value in global_indices):
                raise ValueError("FAISS metadata contains an invalid entry index")
            if any(records[value].phase_name != phase_name for value in global_indices):
                raise ValueError("FAISS phase metadata does not match supplied entries")
            index = instance._faiss.read_index(str(source / phase_record["filename"]))
            if int(index.d) != instance.dimension or int(index.ntotal) != len(global_indices):
                raise ValueError("FAISS index dimensions or row count do not match metadata")
            instance._phase_indices[phase_name] = index
            instance._phase_global_indices[phase_name] = global_indices
        if not instance._phase_indices:
            raise ValueError("FAISS metadata contains no phase indices")
        return instance
