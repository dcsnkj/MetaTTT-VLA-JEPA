"""Batch, encoder, and safe-cache contracts for phase-level embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor

from metattt.memory.retrieval import PhaseEmbeddingEntry
from metattt.schemas import RetrievedPhaseExperience


@dataclass(frozen=True, slots=True)
class PhaseEmbeddingKey:
    """Stable identity of one annotated phase occurrence."""

    video_id: str
    phase_name: str
    span_index: int

    def __post_init__(self) -> None:
        if not isinstance(self.video_id, str) or not self.video_id:
            raise ValueError("video_id must be a non-empty string")
        if not isinstance(self.phase_name, str) or not self.phase_name:
            raise ValueError("phase_name must be a non-empty string")
        if not isinstance(self.span_index, int) or isinstance(self.span_index, bool):
            raise ValueError("span_index must be an integer")
        if self.span_index < 0:
            raise ValueError("span_index must be non-negative")

    def as_tuple(self) -> tuple[str, str, int]:
        return self.video_id, self.phase_name, self.span_index


@dataclass(frozen=True, slots=True)
class PhaseEncoderBatch:
    """Context windows and phase masks consumed by an offline encoder.

    ``video`` retains pre/post context as ``[B,V,T,C,H,W]``. Encoders must use
    ``phase_frame_mask`` when pooling the phase representation, so the cached
    vector represents the annotated phase rather than the complete clip.
    """

    video: Tensor
    phase_frame_mask: Tensor
    keys: tuple[PhaseEmbeddingKey, ...]
    instructions: tuple[str, ...]
    metadata: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        if self.video.ndim != 6:
            raise ValueError("video must have shape [batch, views, time, channels, height, width]")
        batch_size = self.video.shape[0]
        if self.phase_frame_mask.shape != (batch_size, self.video.shape[2]):
            raise ValueError("phase_frame_mask must have shape [batch, time]")
        if not torch.isfinite(self.phase_frame_mask).all():
            raise ValueError("phase_frame_mask must contain only finite values")
        if ((self.phase_frame_mask < 0) | (self.phase_frame_mask > 1)).any():
            raise ValueError("phase_frame_mask values must be in [0, 1]")
        if (self.phase_frame_mask.sum(dim=1) <= 0).any():
            raise ValueError("every encoder sample must contain target-phase mass")
        if len(self.keys) != batch_size:
            raise ValueError("keys length must match the encoder batch size")
        if len(self.instructions) != batch_size:
            raise ValueError("instructions length must match the encoder batch size")
        if len(self.metadata) != batch_size:
            raise ValueError("metadata length must match the encoder batch size")
        if any(not isinstance(key, PhaseEmbeddingKey) for key in self.keys):
            raise ValueError("keys must contain PhaseEmbeddingKey records")
        if any(not isinstance(value, str) or not value for value in self.instructions):
            raise ValueError("instructions must contain non-empty strings")
        if any(not isinstance(value, Mapping) for value in self.metadata):
            raise ValueError("metadata must contain mappings")
        object.__setattr__(self, "metadata", tuple(dict(value) for value in self.metadata))

    @property
    def batch_size(self) -> int:
        return self.video.shape[0]

    def to(self, device: torch.device | str) -> "PhaseEncoderBatch":
        return PhaseEncoderBatch(
            video=self.video.to(device),
            phase_frame_mask=self.phase_frame_mask.to(device),
            keys=self.keys,
            instructions=self.instructions,
            metadata=self.metadata,
        )


@dataclass(frozen=True, slots=True)
class PhaseEncoderOutput:
    """One phase-level visual vector and optional semantic vector per sample."""

    visual_embeddings: Tensor
    semantic_embeddings: Tensor | None = None

    def validate(self, batch_size: int) -> None:
        self._validate_matrix(self.visual_embeddings, batch_size, "visual_embeddings")
        if self.semantic_embeddings is not None:
            self._validate_matrix(
                self.semantic_embeddings, batch_size, "semantic_embeddings"
            )

    @staticmethod
    def _validate_matrix(value: Tensor, batch_size: int, name: str) -> None:
        if not isinstance(value, Tensor) or value.ndim != 2:
            raise ValueError(f"{name} must have shape [batch, dimension]")
        if value.shape[0] != batch_size or value.shape[1] <= 0:
            raise ValueError(f"{name} must have shape [batch, positive dimension]")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain only finite values")
        if (value.norm(dim=1) == 0).any():
            raise ValueError(f"{name} rows must have non-zero norm")


class PhaseEncoder(Protocol):
    """Minimal adapter implemented by V-JEPA2 or compatible encoders."""

    def __call__(self, batch: PhaseEncoderBatch) -> PhaseEncoderOutput: ...


class CallablePhaseEncoder:
    """Thin adapter around callables while the real V-JEPA2 API is audited."""

    def __init__(
        self,
        visual_encoder: Callable[[Tensor, Tensor], Tensor],
        semantic_encoder: Callable[[tuple[str, ...]], Tensor] | None = None,
    ) -> None:
        self.visual_encoder = visual_encoder
        self.semantic_encoder = semantic_encoder

    def __call__(self, batch: PhaseEncoderBatch) -> PhaseEncoderOutput:
        visual = self.visual_encoder(batch.video, batch.phase_frame_mask)
        semantic = (
            None
            if self.semantic_encoder is None
            else self.semantic_encoder(batch.instructions)
        )
        return PhaseEncoderOutput(visual, semantic)


def collate_phase_encoder_batch(
    experiences: Sequence[RetrievedPhaseExperience],
) -> PhaseEncoderBatch:
    """Collate decoded phase windows without converting masks to loss tokens."""

    if not experiences:
        raise ValueError("cannot collate an empty phase encoder batch")
    shapes = {tuple(item.frames.shape) for item in experiences}
    if len(shapes) != 1:
        raise ValueError("all encoder windows must have the same [V,T,C,H,W] shape")

    keys = []
    for item in experiences:
        span_index = item.metadata.get("span_index")
        keys.append(PhaseEmbeddingKey(item.video_id, item.phase_name, span_index))
    return PhaseEncoderBatch(
        video=torch.stack([item.frames for item in experiences]),
        phase_frame_mask=torch.stack(
            [item.phase_frame_mask for item in experiences]
        ),
        keys=tuple(keys),
        instructions=tuple(item.instruction for item in experiences),
        metadata=tuple(item.metadata for item in experiences),
    )


def encode_phase_batches(
    batches: Iterable[PhaseEncoderBatch],
    encoder: PhaseEncoder,
    *,
    device: torch.device | str | None = None,
) -> tuple[PhaseEmbeddingEntry, ...]:
    """Encode a complete phase bank with inference-only, duplicate-safe semantics."""

    entries: list[PhaseEmbeddingEntry] = []
    seen: set[tuple[str, str, int]] = set()
    with torch.inference_mode():
        for batch in batches:
            if not isinstance(batch, PhaseEncoderBatch):
                raise TypeError("batches must yield PhaseEncoderBatch records")
            encoded_batch = batch if device is None else batch.to(device)
            output = encoder(encoded_batch)
            if not isinstance(output, PhaseEncoderOutput):
                raise TypeError("phase encoder must return PhaseEncoderOutput")
            output.validate(batch.batch_size)
            visual = output.visual_embeddings.detach().to(device="cpu", dtype=torch.float32)
            semantic = (
                None
                if output.semantic_embeddings is None
                else output.semantic_embeddings.detach().to(
                    device="cpu", dtype=torch.float32
                )
            )
            for index, key in enumerate(batch.keys):
                identity = key.as_tuple()
                if identity in seen:
                    raise ValueError(f"duplicate encoded phase occurrence: {identity}")
                seen.add(identity)
                metadata = dict(batch.metadata[index])
                entries.append(
                    PhaseEmbeddingEntry(
                        video_id=key.video_id,
                        phase_name=key.phase_name,
                        span_index=key.span_index,
                        visual_embedding=visual[index],
                        semantic_embedding=(
                            None if semantic is None else semantic[index]
                        ),
                        failure_types=tuple(metadata.get("failure_types", ())),
                        capability_labels=tuple(
                            metadata.get("capability_labels", ())
                        ),
                        domain_labels=tuple(metadata.get("domain_labels", ())),
                        metadata=metadata,
                    )
                )
    if not entries:
        raise ValueError("phase encoder produced no entries")
    return tuple(entries)


_CACHE_SCHEMA_VERSION = 1


def _json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("phase embedding metadata must be JSON serializable") from error


def _bytes_tensor(value: bytes) -> Tensor:
    return torch.tensor(list(value), dtype=torch.uint8)


def _tensor_bytes(value: Tensor) -> bytes:
    return value.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()


def phase_visual_entries_fingerprint(
    entries: Sequence[PhaseEmbeddingEntry],
) -> str:
    """Bind an acceleration index to exact entry order, keys, and vectors."""

    digest = hashlib.sha256()
    for entry in entries:
        digest.update(_json_bytes((entry.video_id, entry.phase_name, entry.span_index)))
        digest.update(_tensor_bytes(entry.visual_embedding))
    return digest.hexdigest()


def _cache_metadata(entries: Sequence[PhaseEmbeddingEntry]) -> list[dict[str, Any]]:
    return [
        {
            "video_id": entry.video_id,
            "phase_name": entry.phase_name,
            "span_index": entry.span_index,
            "failure_types": list(entry.failure_types),
            "capability_labels": list(entry.capability_labels),
            "domain_labels": list(entry.domain_labels),
            "metadata": dict(entry.metadata),
        }
        for entry in entries
    ]


def save_phase_embedding_cache(
    path: str | Path,
    entries: Sequence[PhaseEmbeddingEntry],
) -> None:
    """Persist phase vectors in a weights-only-loadable Torch archive."""

    records = tuple(entries)
    if not records:
        raise ValueError("cannot save an empty phase embedding cache")
    visual = torch.stack([entry.visual_embedding for entry in records]).to(
        dtype=torch.float32
    )
    semantic_dimensions = {
        entry.semantic_embedding.numel()
        for entry in records
        if entry.semantic_embedding is not None
    }
    if len(semantic_dimensions) > 1:
        raise ValueError("all semantic embeddings must have the same dimension")
    semantic_dimension = next(iter(semantic_dimensions), 0)
    semantic_present = torch.tensor(
        [entry.semantic_embedding is not None for entry in records], dtype=torch.bool
    )
    semantic = torch.zeros((len(records), semantic_dimension), dtype=torch.float32)
    for index, entry in enumerate(records):
        if entry.semantic_embedding is not None:
            semantic[index] = entry.semantic_embedding

    metadata_bytes = _json_bytes(_cache_metadata(records))
    digest = hashlib.sha256()
    digest.update(metadata_bytes)
    digest.update(_tensor_bytes(visual))
    digest.update(_tensor_bytes(semantic))
    digest.update(semantic_present.numpy().tobytes())
    payload = {
        "schema_version": torch.tensor([_CACHE_SCHEMA_VERSION], dtype=torch.int64),
        "visual_embeddings": visual,
        "semantic_embeddings": semantic,
        "semantic_present": semantic_present,
        "metadata_utf8": _bytes_tensor(metadata_bytes),
        "sha256_utf8": _bytes_tensor(digest.hexdigest().encode("ascii")),
    }

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = stream.name
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _decode_tensor_text(value: Any, name: str) -> str:
    if not isinstance(value, Tensor) or value.dtype != torch.uint8 or value.ndim != 1:
        raise ValueError(f"invalid {name} in phase embedding cache")
    return bytes(value.tolist()).decode("utf-8")


def load_phase_embedding_cache(path: str | Path) -> tuple[PhaseEmbeddingEntry, ...]:
    """Load and integrity-check a cache without permitting arbitrary pickle code."""

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    required = {
        "schema_version",
        "visual_embeddings",
        "semantic_embeddings",
        "semantic_present",
        "metadata_utf8",
        "sha256_utf8",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid phase embedding cache fields")
    version = payload["schema_version"]
    if not isinstance(version, Tensor) or version.tolist() != [_CACHE_SCHEMA_VERSION]:
        raise ValueError("unsupported phase embedding cache schema version")

    visual = payload["visual_embeddings"]
    semantic = payload["semantic_embeddings"]
    semantic_present = payload["semantic_present"]
    if not isinstance(visual, Tensor) or visual.ndim != 2:
        raise ValueError("invalid visual embedding matrix in cache")
    if not isinstance(semantic, Tensor) or semantic.ndim != 2:
        raise ValueError("invalid semantic embedding matrix in cache")
    if not isinstance(semantic_present, Tensor) or semantic_present.shape != (visual.shape[0],):
        raise ValueError("invalid semantic presence mask in cache")
    if semantic.shape[0] != visual.shape[0]:
        raise ValueError("visual and semantic cache row counts do not match")

    metadata_text = _decode_tensor_text(payload["metadata_utf8"], "metadata")
    stored_digest = _decode_tensor_text(payload["sha256_utf8"], "checksum")
    digest = hashlib.sha256()
    digest.update(metadata_text.encode("utf-8"))
    digest.update(_tensor_bytes(visual))
    digest.update(_tensor_bytes(semantic))
    digest.update(semantic_present.to(dtype=torch.bool).numpy().tobytes())
    if digest.hexdigest() != stored_digest:
        raise ValueError("phase embedding cache checksum mismatch")

    metadata = json.loads(metadata_text)
    if not isinstance(metadata, list) or len(metadata) != visual.shape[0]:
        raise ValueError("phase embedding cache metadata row count does not match")
    entries = []
    for index, record in enumerate(metadata):
        if not isinstance(record, Mapping):
            raise ValueError("phase embedding cache metadata rows must be objects")
        entries.append(
            PhaseEmbeddingEntry(
                video_id=record["video_id"],
                phase_name=record["phase_name"],
                span_index=record["span_index"],
                visual_embedding=visual[index],
                semantic_embedding=(
                    semantic[index] if bool(semantic_present[index]) else None
                ),
                failure_types=tuple(record.get("failure_types", ())),
                capability_labels=tuple(record.get("capability_labels", ())),
                domain_labels=tuple(record.get("domain_labels", ())),
                metadata=record.get("metadata", {}),
            )
        )
    return tuple(entries)
