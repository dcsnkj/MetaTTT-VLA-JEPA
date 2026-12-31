"""Validated manifest records for a phase-indexed video experience bank.

Frame spans use half-open intervals: ``start_frame`` is included and
``end_frame`` is excluded.  A video may contain multiple disjoint occurrences
of the same phase, which are kept as separate :class:`PhaseSpan` records.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def _string_tuple(values: Sequence[str], name: str) -> tuple[str, ...]:
    result = tuple(values)
    if any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"{name} must contain non-empty strings")
    return result


@dataclass(frozen=True, slots=True)
class PhaseSpan:
    """One half-open phase occurrence in original-video frame coordinates."""

    phase_name: str
    start_frame: int
    end_frame: int
    confidence: float = 1.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.phase_name, str) or not self.phase_name:
            raise ValueError("phase_name must be a non-empty string")
        if not isinstance(self.start_frame, int) or isinstance(self.start_frame, bool):
            raise ValueError("start_frame must be an integer")
        if not isinstance(self.end_frame, int) or isinstance(self.end_frame, bool):
            raise ValueError("end_frame must be an integer")
        if self.start_frame < 0 or self.end_frame <= self.start_frame:
            raise ValueError("phase span must satisfy 0 <= start_frame < end_frame")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be finite and in [0, 1]")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")


@dataclass(frozen=True, slots=True)
class VideoRecord:
    """A source video and all of its annotated phase occurrences."""

    video_id: str
    video_path: str
    num_frames: int
    fps: float
    instruction: str
    phase_spans: tuple[PhaseSpan, ...]
    source: str = "custom"
    viewpoint: str = "unknown"
    object_labels: tuple[str, ...] = ()
    action_labels: tuple[str, ...] = ()
    visual_embedding_id: str | None = None
    semantic_embedding_id: str | None = None
    quality_score: float = 1.0
    license_tag: str = "unknown"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.video_id, str) or not self.video_id:
            raise ValueError("video_id must be a non-empty string")
        if not isinstance(self.video_path, str) or not self.video_path:
            raise ValueError("video_path must be a non-empty string")
        if not isinstance(self.num_frames, int) or isinstance(self.num_frames, bool):
            raise ValueError("num_frames must be an integer")
        if self.num_frames <= 0:
            raise ValueError("num_frames must be positive")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be finite and positive")
        if not isinstance(self.instruction, str) or not self.instruction:
            raise ValueError("instruction must be a non-empty string")
        spans = tuple(self.phase_spans)
        if not spans:
            raise ValueError("phase_spans must contain at least one span")
        for span in spans:
            if not isinstance(span, PhaseSpan):
                raise ValueError("phase_spans must contain PhaseSpan records")
            if span.end_frame > self.num_frames:
                raise ValueError(
                    f"phase span {span.phase_name!r} ends at {span.end_frame}, "
                    f"past num_frames={self.num_frames}"
                )
        if not math.isfinite(self.quality_score) or not 0 <= self.quality_score <= 1:
            raise ValueError("quality_score must be finite and in [0, 1]")
        for name, value in (
            ("visual_embedding_id", self.visual_embedding_id),
            ("semantic_embedding_id", self.semantic_embedding_id),
        ):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} must be a non-empty string when provided")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        object.__setattr__(self, "phase_spans", spans)
        object.__setattr__(
            self, "object_labels", _string_tuple(self.object_labels, "object_labels")
        )
        object.__setattr__(
            self, "action_labels", _string_tuple(self.action_labels, "action_labels")
        )

    def spans_for(self, phase_name: str) -> tuple[PhaseSpan, ...]:
        """Return every occurrence of ``phase_name`` in annotation order."""

        return tuple(span for span in self.phase_spans if span.phase_name == phase_name)


class PhaseManifest:
    """An immutable collection with unique video identifiers."""

    def __init__(self, videos: Iterable[VideoRecord]) -> None:
        self._videos = tuple(videos)
        if not self._videos:
            raise ValueError("manifest must contain at least one video")
        by_id: dict[str, VideoRecord] = {}
        for video in self._videos:
            if not isinstance(video, VideoRecord):
                raise ValueError("manifest entries must be VideoRecord objects")
            if video.video_id in by_id:
                raise ValueError(f"duplicate video_id: {video.video_id}")
            by_id[video.video_id] = video
        self._by_id = by_id

    def __len__(self) -> int:
        return len(self._videos)

    def __iter__(self):
        return iter(self._videos)

    def __getitem__(self, video_id: str) -> VideoRecord:
        try:
            return self._by_id[video_id]
        except KeyError as error:
            raise KeyError(f"unknown video_id: {video_id}") from error

    @classmethod
    def load(cls, path: str | Path) -> "PhaseManifest":
        """Load a JSON list/object or a JSONL file.

        JSON accepts either a top-level list or ``{"videos": [...]}``.  JSONL
        uses one video record per non-empty line.
        """

        source = Path(path)
        if source.suffix.lower() == ".jsonl":
            raw_records: list[Mapping[str, Any]] = []
            with source.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"invalid JSONL at line {line_number}: {error}") from error
                    if not isinstance(item, Mapping):
                        raise ValueError(f"JSONL line {line_number} must contain an object")
                    raw_records.append(item)
        else:
            with source.open("r", encoding="utf-8") as stream:
                payload = json.load(stream)
            if isinstance(payload, Mapping):
                if "videos" not in payload:
                    raise ValueError("JSON object must contain a 'videos' list")
                raw_records = payload["videos"]
            else:
                raw_records = payload
            if not isinstance(raw_records, list):
                raise ValueError("manifest JSON must contain a list of videos")

        return cls(_video_from_mapping(item, index) for index, item in enumerate(raw_records))


def _phase_span_from_mapping(raw: Mapping[str, Any]) -> PhaseSpan:
    if not isinstance(raw, Mapping):
        raise ValueError("each phase span must be an object")
    return PhaseSpan(
        phase_name=raw.get("phase_name", raw.get("name")),
        start_frame=raw.get("start_frame", raw.get("phase_start_frame")),
        end_frame=raw.get("end_frame", raw.get("phase_end_frame")),
        confidence=raw.get("confidence", raw.get("phase_confidence", 1.0)),
        metadata=raw.get("metadata", {}),
    )


def _expand_phase_spans(raw: Mapping[str, Any]) -> tuple[PhaseSpan, ...]:
    if "phase_spans" in raw:
        spans_raw = raw["phase_spans"]
        if not isinstance(spans_raw, list):
            raise ValueError("phase_spans must be a list")
        return tuple(_phase_span_from_mapping(span) for span in spans_raw)

    if "phases" in raw:
        phases = raw["phases"]
        if not isinstance(phases, Mapping):
            raise ValueError("phases must map phase names to one or more spans")
        spans: list[PhaseSpan] = []
        for phase_name, occurrences in phases.items():
            if isinstance(occurrences, Mapping):
                occurrences = [occurrences]
            if not isinstance(occurrences, list):
                raise ValueError(f"phases[{phase_name!r}] must be an object or list")
            for occurrence in occurrences:
                if not isinstance(occurrence, Mapping):
                    raise ValueError(f"phases[{phase_name!r}] entries must be objects")
                normalized = dict(occurrence)
                normalized.setdefault("phase_name", phase_name)
                spans.append(_phase_span_from_mapping(normalized))
        return tuple(spans)

    legacy_keys = {"phase_name", "phase_start_frame", "phase_end_frame"}
    if legacy_keys.issubset(raw):
        return (_phase_span_from_mapping(raw),)
    raise ValueError("video record must define phase_spans, phases, or legacy phase fields")


def _video_from_mapping(raw: Mapping[str, Any], index: int) -> VideoRecord:
    if not isinstance(raw, Mapping):
        raise ValueError(f"video record {index} must be an object")
    try:
        return VideoRecord(
            video_id=raw["video_id"],
            video_path=raw["video_path"],
            num_frames=raw["num_frames"],
            fps=raw["fps"],
            instruction=raw["instruction"],
            phase_spans=_expand_phase_spans(raw),
            source=raw.get("source", "custom"),
            viewpoint=raw.get("viewpoint", "unknown"),
            object_labels=tuple(raw.get("object_labels", ())),
            action_labels=tuple(raw.get("action_labels", ())),
            visual_embedding_id=raw.get("visual_embedding_id"),
            semantic_embedding_id=raw.get("semantic_embedding_id"),
            quality_score=raw.get("quality_score", 1.0),
            license_tag=raw.get("license_tag", "unknown"),
            metadata=raw.get("metadata", {}),
        )
    except KeyError as error:
        raise ValueError(f"video record {index} is missing required field {error.args[0]!r}") from error
