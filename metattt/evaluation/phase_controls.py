"""Explicit temporal controls for event-only banks; never inferred phase labels."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from metattt.data import PhaseSelection, PhaseWindowConfig
from metattt.memory import PhaseManifest, PhaseSpan

TEMPORAL_OFFSET_PHASE = "temporal_offset_control"


def temporal_offset_manifest(
    manifest: PhaseManifest,
    selections: Sequence[PhaseSelection],
    *,
    offset_frames: int,
    window_config: PhaseWindowConfig,
) -> PhaseManifest:
    """Derive equal-length, non-overlapping control spans without mutating input.

    Offset is measured in original frames relative to each selected span. No
    clamping/fallback is allowed: boundary/overlap errors must fail identically
    across conditions instead of silently changing the token budget.
    """

    if not isinstance(offset_frames, int) or isinstance(offset_frames, bool) or offset_frames == 0:
        raise ValueError("wrong-phase offset must be a non-zero integer")
    by_id = {s.video_id: s for s in selections}
    if len(by_id) != len(selections):
        raise ValueError("temporal controls require unique video selections")
    derived = []
    for video in manifest:
        selection = by_id.get(video.video_id)
        if selection is None:
            derived.append(video)
            continue
        spans = video.spans_for(selection.phase_name)
        if selection.span_index >= len(spans):
            raise ValueError(f"{video.video_id}: missing reference phase")
        reference = spans[selection.span_index]
        start = reference.start_frame + offset_frames
        end = reference.end_frame + offset_frames
        if (
            start - window_config.pre_context_frames < 0
            or end + window_config.post_context_frames > video.num_frames
        ):
            raise ValueError(f"{video.video_id}: temporal-offset window is outside the video")
        if any(start < s.end_frame and s.start_frame < end for s in spans):
            raise ValueError(f"{video.video_id}: temporal-offset target overlaps the diagnosed phase")
        if video.spans_for(TEMPORAL_OFFSET_PHASE):
            raise ValueError(f"{video.video_id}: reserved temporal control phase already exists")
        control = PhaseSpan(
            TEMPORAL_OFFSET_PHASE, start, end, confidence=reference.confidence,
            metadata={
                "control_protocol": "temporal_offset_not_native_phase",
                "offset_frames": offset_frames,
                "reference_phase": selection.phase_name,
                "reference_span_index": selection.span_index,
                "reference_start_frame": reference.start_frame,
                "reference_end_frame": reference.end_frame,
            },
        )
        derived.append(replace(video, phase_spans=video.phase_spans + (control,)))
    missing = set(by_id) - {video.video_id for video in manifest}
    if missing:
        raise ValueError(f"unknown temporal-control video ids: {sorted(missing)}")
    return PhaseManifest(derived)
