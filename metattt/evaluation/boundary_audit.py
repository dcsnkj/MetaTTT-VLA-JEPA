"""Evaluate per-episode phase boundaries against manually reviewed LIBERO clips."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from metattt.diagnostics.oracle import PHASE_NAMES
from metattt.evaluation.phase_metrics import (
    PhaseClassMetrics,
    PhaseSequenceMetrics,
    evaluate_phase_sequence,
)

SCHEMA_VERSION = "metattt.boundary_audit.v1"


@dataclass(frozen=True, slots=True)
class PhaseSegment:
    phase_name: str
    start_step: int
    end_step: int


@dataclass(frozen=True, slots=True)
class BoundaryEpisodeAudit:
    episode_id: str
    suite: str
    task_id: int
    init_state_id: int
    capture_path: str
    capture_sha256: str
    start_step: int
    end_step: int
    reference_segments: tuple[PhaseSegment, ...]
    predicted_segments: tuple[PhaseSegment, ...]
    metrics: PhaseSequenceMetrics
    review_notes: str


@dataclass(frozen=True, slots=True)
class BoundaryAudit:
    schema_version: str
    boundary_tolerance: int
    episode_count: int
    evaluated_frames: int
    provenance: Mapping[str, Any]
    metrics: PhaseSequenceMetrics
    episodes: tuple[BoundaryEpisodeAudit, ...]


def _require_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _require_int(value: Any, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return value


def _require_string(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_capture_path(capture_root: Path, relative_path: str) -> Path:
    candidate = Path(relative_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("capture_path must be relative and cannot contain '..'")
    resolved_root = capture_root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ValueError("capture_path escapes capture_root")
    return resolved


def _load_json(path: Path, *, name: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"{name} does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{name} is not valid JSON: {path}") from error
    return _require_mapping(value, name=name)


def _parse_reference_segments(
    values: Any,
    *,
    start_step: int,
    end_step: int,
) -> tuple[PhaseSegment, ...]:
    if not isinstance(values, list) or not values:
        raise ValueError("reference_segments must be a non-empty list")
    segments: list[PhaseSegment] = []
    expected_start = start_step
    for index, raw_segment in enumerate(values):
        segment = _require_mapping(raw_segment, name=f"reference_segments[{index}]")
        phase_name = _require_string(
            segment.get("phase"), name=f"reference_segments[{index}].phase"
        )
        if phase_name not in PHASE_NAMES:
            raise ValueError(f"unknown reference phase: {phase_name!r}")
        segment_start = _require_int(
            segment.get("start_step"),
            name=f"reference_segments[{index}].start_step",
        )
        segment_end = _require_int(
            segment.get("end_step"),
            name=f"reference_segments[{index}].end_step",
        )
        if segment_start != expected_start:
            raise ValueError(
                "reference_segments must be contiguous and exactly cover the evaluation window"
            )
        if segment_end <= segment_start or segment_end > end_step:
            raise ValueError("reference segment has an invalid half-open interval")
        segments.append(PhaseSegment(phase_name, segment_start, segment_end))
        expected_start = segment_end
    if expected_start != end_step:
        raise ValueError(
            "reference_segments must be contiguous and exactly cover the evaluation window"
        )
    return tuple(segments)


def _expand_segments(segments: Sequence[PhaseSegment]) -> tuple[str, ...]:
    return tuple(
        segment.phase_name
        for segment in segments
        for _ in range(segment.start_step, segment.end_step)
    )


def _compress_labels(labels: Sequence[str], *, start_step: int) -> tuple[PhaseSegment, ...]:
    if not labels:
        raise ValueError("cannot compress an empty label sequence")
    result: list[PhaseSegment] = []
    run_start = start_step
    run_phase = labels[0]
    for offset, phase_name in enumerate(labels[1:], start=1):
        if phase_name != run_phase:
            result.append(PhaseSegment(run_phase, run_start, start_step + offset))
            run_start = start_step + offset
            run_phase = phase_name
    result.append(PhaseSegment(run_phase, run_start, start_step + len(labels)))
    return tuple(result)


def _capture_labels(
    capture: Mapping[str, Any],
    *,
    start_step: int,
    end_step: int,
) -> tuple[str, ...]:
    raw_steps = capture.get("steps")
    if not isinstance(raw_steps, list):
        raise ValueError("capture.steps must be a list")
    phase_by_step: dict[int, str] = {}
    for index, raw_step in enumerate(raw_steps):
        step = _require_mapping(raw_step, name=f"capture.steps[{index}]")
        step_index = _require_int(step.get("step"), name=f"capture.steps[{index}].step")
        phase_name = _require_string(
            step.get("phase"), name=f"capture.steps[{index}].phase"
        )
        if phase_name not in PHASE_NAMES:
            raise ValueError(f"capture contains unknown phase: {phase_name!r}")
        if step_index in phase_by_step:
            raise ValueError(f"capture contains duplicate step {step_index}")
        phase_by_step[step_index] = phase_name
    missing = [step for step in range(start_step, end_step) if step not in phase_by_step]
    if missing:
        raise ValueError(f"capture is missing evaluation steps: {missing}")
    return tuple(phase_by_step[step] for step in range(start_step, end_step))


def _aggregate_metrics(
    episodes: Sequence[BoundaryEpisodeAudit],
) -> PhaseSequenceMetrics:
    total_frames = sum(episode.end_step - episode.start_step for episode in episodes)
    correct_frames = sum(
        episode.metrics.frame_accuracy * (episode.end_step - episode.start_step)
        for episode in episodes
    )
    aggregate_classes: list[PhaseClassMetrics] = []
    for phase_name in PHASE_NAMES:
        class_metrics = [
            metric
            for episode in episodes
            for metric in episode.metrics.per_phase
            if metric.phase_name == phase_name
        ]
        if not class_metrics:
            continue
        intersection = sum(metric.intersection for metric in class_metrics)
        union = sum(metric.union for metric in class_metrics)
        reference_frames = sum(metric.reference_frames for metric in class_metrics)
        predicted_frames = sum(
            metric.union - metric.reference_frames + metric.intersection
            for metric in class_metrics
        )
        aggregate_classes.append(
            PhaseClassMetrics(
                phase_name=phase_name,
                intersection=intersection,
                union=union,
                reference_frames=reference_frames,
                iou=intersection / union,
                f1=2 * intersection / (predicted_frames + reference_frames),
            )
        )

    matched_boundaries = sum(episode.metrics.matched_boundaries for episode in episodes)
    predicted_boundaries = sum(episode.metrics.predicted_boundaries for episode in episodes)
    reference_boundaries = sum(episode.metrics.reference_boundaries for episode in episodes)
    if not predicted_boundaries and not reference_boundaries:
        boundary_precision = boundary_recall = boundary_f1 = 1.0
    else:
        boundary_precision = (
            matched_boundaries / predicted_boundaries if predicted_boundaries else 0.0
        )
        boundary_recall = (
            matched_boundaries / reference_boundaries if reference_boundaries else 0.0
        )
        boundary_f1 = (
            2 * boundary_precision * boundary_recall / (boundary_precision + boundary_recall)
            if boundary_precision + boundary_recall
            else 0.0
        )

    return PhaseSequenceMetrics(
        frame_accuracy=correct_frames / total_frames,
        macro_iou=sum(metric.iou for metric in aggregate_classes) / len(aggregate_classes),
        macro_f1=sum(metric.f1 for metric in aggregate_classes) / len(aggregate_classes),
        boundary_precision=boundary_precision,
        boundary_recall=boundary_recall,
        boundary_f1=boundary_f1,
        matched_boundaries=matched_boundaries,
        predicted_boundaries=predicted_boundaries,
        reference_boundaries=reference_boundaries,
        per_phase=tuple(aggregate_classes),
    )


def evaluate_boundary_audit(
    fixture_path: str | Path,
    *,
    capture_root: str | Path = ".",
    boundary_tolerance: int | None = None,
) -> BoundaryAudit:
    """Load a manual audit fixture and evaluate each episode independently."""

    fixture_path = Path(fixture_path)
    fixture = _load_json(fixture_path, name="fixture")
    if fixture.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}")
    provenance = _require_mapping(fixture.get("provenance"), name="provenance")
    if boundary_tolerance is None:
        boundary_tolerance = _require_int(
            fixture.get("boundary_tolerance"), name="boundary_tolerance"
        )
    if boundary_tolerance < 0:
        raise ValueError("boundary_tolerance must be non-negative")
    raw_episodes = fixture.get("episodes")
    if not isinstance(raw_episodes, list) or not raw_episodes:
        raise ValueError("episodes must be a non-empty list")

    capture_root = Path(capture_root)
    seen_episode_ids: set[str] = set()
    episodes: list[BoundaryEpisodeAudit] = []
    for index, raw_episode in enumerate(raw_episodes):
        episode = _require_mapping(raw_episode, name=f"episodes[{index}]")
        episode_id = _require_string(
            episode.get("episode_id"), name=f"episodes[{index}].episode_id"
        )
        if episode_id in seen_episode_ids:
            raise ValueError(f"duplicate episode_id: {episode_id!r}")
        seen_episode_ids.add(episode_id)
        relative_capture_path = _require_string(
            episode.get("capture_path"), name=f"episodes[{index}].capture_path"
        )
        capture_path = _resolve_capture_path(capture_root, relative_capture_path)
        expected_sha256 = _require_string(
            episode.get("capture_sha256"), name=f"episodes[{index}].capture_sha256"
        ).lower()
        actual_sha256 = _sha256(capture_path)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"capture SHA-256 mismatch for {episode_id}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
        capture = _load_json(capture_path, name=f"capture for {episode_id}")
        suite = _require_string(episode.get("suite"), name=f"episodes[{index}].suite")
        task_id = _require_int(episode.get("task_id"), name=f"episodes[{index}].task_id")
        init_state_id = _require_int(
            episode.get("init_state_id"), name=f"episodes[{index}].init_state_id"
        )
        for field_name, expected in (
            ("suite", suite),
            ("task_id", task_id),
            ("init_state_id", init_state_id),
        ):
            if capture.get(field_name) != expected:
                raise ValueError(
                    f"capture {field_name} does not match fixture for {episode_id}"
                )
        window = _require_mapping(
            episode.get("evaluation_window"),
            name=f"episodes[{index}].evaluation_window",
        )
        start_step = _require_int(
            window.get("start_step"), name=f"episodes[{index}].start_step"
        )
        end_step = _require_int(
            window.get("end_step"), name=f"episodes[{index}].end_step"
        )
        if start_step < 0 or end_step <= start_step:
            raise ValueError("evaluation_window must be a non-empty half-open interval")
        reference_segments = _parse_reference_segments(
            episode.get("reference_segments"),
            start_step=start_step,
            end_step=end_step,
        )
        reference = _expand_segments(reference_segments)
        predicted = _capture_labels(capture, start_step=start_step, end_step=end_step)
        metrics = evaluate_phase_sequence(
            predicted,
            reference,
            boundary_tolerance=boundary_tolerance,
        )
        episodes.append(
            BoundaryEpisodeAudit(
                episode_id=episode_id,
                suite=suite,
                task_id=task_id,
                init_state_id=init_state_id,
                capture_path=relative_capture_path,
                capture_sha256=actual_sha256,
                start_step=start_step,
                end_step=end_step,
                reference_segments=reference_segments,
                predicted_segments=_compress_labels(predicted, start_step=start_step),
                metrics=metrics,
                review_notes=str(episode.get("review_notes", "")),
            )
        )

    episode_tuple = tuple(episodes)
    return BoundaryAudit(
        schema_version=SCHEMA_VERSION,
        boundary_tolerance=boundary_tolerance,
        episode_count=len(episode_tuple),
        evaluated_frames=sum(
            episode.end_step - episode.start_step for episode in episode_tuple
        ),
        provenance=dict(provenance),
        metrics=_aggregate_metrics(episode_tuple),
        episodes=episode_tuple,
    )


def boundary_audit_to_dict(audit: BoundaryAudit) -> dict[str, Any]:
    """Convert an audit result to a JSON-serializable dictionary."""

    return asdict(audit)
