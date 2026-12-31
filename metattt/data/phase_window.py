"""Plan fixed-length decoded clips around an annotated target phase."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

from metattt.memory import PhaseSpan, VideoRecord

MaskMode = Literal["hard", "soft"]
ShortVideoPolicy = Literal["error", "repeat"]


@dataclass(frozen=True, slots=True)
class PhaseWindowConfig:
    """Sampling policy in original-video frame coordinates."""

    num_frames: int
    pre_context_frames: int
    post_context_frames: int
    mask_mode: MaskMode = "hard"
    soft_boundary_frames: int = 0
    short_video_policy: ShortVideoPolicy = "error"

    def __post_init__(self) -> None:
        if not isinstance(self.num_frames, int) or self.num_frames <= 0:
            raise ValueError("num_frames must be a positive integer")
        if not isinstance(self.pre_context_frames, int) or self.pre_context_frames < 0:
            raise ValueError("pre_context_frames must be a non-negative integer")
        if not isinstance(self.post_context_frames, int) or self.post_context_frames < 0:
            raise ValueError("post_context_frames must be a non-negative integer")
        if self.mask_mode not in {"hard", "soft"}:
            raise ValueError(f"unsupported mask_mode: {self.mask_mode}")
        if not isinstance(self.soft_boundary_frames, int) or self.soft_boundary_frames < 0:
            raise ValueError("soft_boundary_frames must be a non-negative integer")
        if self.mask_mode == "hard" and self.soft_boundary_frames:
            raise ValueError("soft_boundary_frames is only valid for mask_mode='soft'")
        if self.short_video_policy not in {"error", "repeat"}:
            raise ValueError(
                f"unsupported short_video_policy: {self.short_video_policy}"
            )


@dataclass(frozen=True, slots=True)
class PhaseWindowPlan:
    """A decoded clip plus an auditable original-to-decoded frame mapping."""

    video_id: str
    phase_name: str
    span_index: int
    span: PhaseSpan
    window_start_frame: int
    window_end_frame: int
    original_frame_indices: tuple[int, ...]
    phase_frame_weights: tuple[float, ...]
    original_to_decoded: Mapping[int, tuple[int, ...]]

    def __post_init__(self) -> None:
        if len(self.original_frame_indices) != len(self.phase_frame_weights):
            raise ValueError("sampled indices and phase weights must have equal length")
        if not any(weight > 0 for weight in self.phase_frame_weights):
            raise ValueError("planned window contains no target-phase mass")


@dataclass(frozen=True, slots=True)
class FullVideoWindowPlan:
    """A fixed-size sample spanning the complete source-video duration.

    VLA-JEPA accepts a fixed number of frames, so the full-video baseline
    samples that many frames uniformly over the whole source clip and assigns
    loss mass to every resulting future tubelet.  It must not be confused with
    the phase-local context window used by the MetaTTT condition.
    """

    video_id: str
    original_frame_indices: tuple[int, ...]
    original_to_decoded: Mapping[int, tuple[int, ...]]

    def __post_init__(self) -> None:
        if not self.video_id:
            raise ValueError("video_id must be non-empty")
        if not self.original_frame_indices:
            raise ValueError("full-video plan must contain sampled frames")


def _expand_window(
    start: int, end: int, *, total_frames: int, required_frames: int
) -> tuple[int, int]:
    """Expand a clipped preferred window so strict sampling needs no padding."""

    missing = max(0, required_frames - (end - start))
    add_left = min(start, (missing + 1) // 2)
    start -= add_left
    missing -= add_left
    add_right = min(total_frames - end, missing)
    end += add_right
    missing -= add_right
    if missing:
        add_left = min(start, missing)
        start -= add_left
        missing -= add_left
    if missing:
        end += min(total_frames - end, missing)
    return start, end


def _uniform_indices(start: int, end: int, count: int) -> list[int]:
    """Sample bin centers; unique whenever the source interval is long enough."""

    length = end - start
    return [start + ((2 * index + 1) * length) // (2 * count) for index in range(count)]


def _ensure_phase_sample(indices: list[int], span: PhaseSpan) -> None:
    if any(span.start_frame <= frame < span.end_frame for frame in indices):
        return
    target_frame = (span.start_frame + span.end_frame - 1) // 2
    replace_at = min(
        range(len(indices)), key=lambda index: abs(indices[index] - target_frame)
    )
    indices[replace_at] = target_frame
    indices.sort()


def _phase_weight(frame: int, span: PhaseSpan, config: PhaseWindowConfig) -> float:
    if span.start_frame <= frame < span.end_frame:
        return 1.0
    if config.mask_mode == "hard" or config.soft_boundary_frames == 0:
        return 0.0

    margin = config.soft_boundary_frames
    if span.start_frame - margin <= frame < span.start_frame:
        distance = span.start_frame - frame
        return 1.0 - distance / (margin + 1)
    if span.end_frame <= frame < span.end_frame + margin:
        distance = frame - span.end_frame + 1
        return 1.0 - distance / (margin + 1)
    return 0.0


def plan_full_video_window(
    video: VideoRecord,
    *,
    num_frames: int,
    short_video_policy: ShortVideoPolicy = "error",
) -> FullVideoWindowPlan:
    """Uniformly sample the entire video for the explicit full-video control."""

    if not isinstance(num_frames, int) or isinstance(num_frames, bool) or num_frames <= 0:
        raise ValueError("num_frames must be a positive integer")
    if short_video_policy not in {"error", "repeat"}:
        raise ValueError(f"unsupported short_video_policy: {short_video_policy}")
    if video.num_frames < num_frames and short_video_policy == "error":
        raise ValueError(
            f"video {video.video_id!r} has {video.num_frames} frames, fewer than "
            f"required num_frames={num_frames}"
        )

    indices = tuple(_uniform_indices(0, video.num_frames, num_frames))
    mapping: dict[int, list[int]] = {}
    for decoded_index, original_index in enumerate(indices):
        mapping.setdefault(original_index, []).append(decoded_index)
    return FullVideoWindowPlan(
        video_id=video.video_id,
        original_frame_indices=indices,
        original_to_decoded={key: tuple(value) for key, value in mapping.items()},
    )


def plan_phase_window(
    video: VideoRecord,
    phase_name: str,
    config: PhaseWindowConfig,
    *,
    span_index: int = 0,
) -> PhaseWindowPlan:
    """Plan ``[pre-context][target phase][post-context]`` for one occurrence.

    The decoder always receives exactly ``config.num_frames`` indices.  Videos
    shorter than that fail by default; ``repeat`` is an explicit opt-in for
    experiments that require deterministic repeated-frame padding.
    """

    spans = video.spans_for(phase_name)
    if not spans:
        raise KeyError(f"video {video.video_id!r} has no phase {phase_name!r}")
    if not isinstance(span_index, int) or not 0 <= span_index < len(spans):
        raise IndexError(
            f"span_index={span_index} is invalid for {len(spans)} {phase_name!r} spans"
        )
    span = spans[span_index]

    if video.num_frames < config.num_frames and config.short_video_policy == "error":
        raise ValueError(
            f"video {video.video_id!r} has {video.num_frames} frames, fewer than "
            f"required num_frames={config.num_frames}"
        )

    start = max(0, span.start_frame - config.pre_context_frames)
    end = min(video.num_frames, span.end_frame + config.post_context_frames)
    if video.num_frames >= config.num_frames:
        start, end = _expand_window(
            start,
            end,
            total_frames=video.num_frames,
            required_frames=config.num_frames,
        )

    indices = _uniform_indices(start, end, config.num_frames)
    _ensure_phase_sample(indices, span)
    weights = tuple(_phase_weight(frame, span, config) for frame in indices)

    mapping: dict[int, list[int]] = {}
    for decoded_index, original_index in enumerate(indices):
        mapping.setdefault(original_index, []).append(decoded_index)

    return PhaseWindowPlan(
        video_id=video.video_id,
        phase_name=phase_name,
        span_index=span_index,
        span=span,
        window_start_frame=start,
        window_end_frame=end,
        original_frame_indices=tuple(indices),
        phase_frame_weights=weights,
        original_to_decoded={key: tuple(value) for key, value in mapping.items()},
    )
