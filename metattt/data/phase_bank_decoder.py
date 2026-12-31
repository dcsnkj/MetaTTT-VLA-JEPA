"""Select the decoder declared by a phase-bank manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from torch import Tensor

from metattt.data.image_sequence_decoder import (
    ImageSequenceFrameDecoder,
    MultiViewImageSequenceFrameDecoder,
)
from metattt.data.multiview_opencv_decoder import MultiViewOpenCVFrameDecoder
from metattt.memory import PhaseManifest


PhaseBankDecoder = Callable[[str, tuple[int, ...]], Tensor]


def build_phase_bank_decoder(
    manifest: PhaseManifest,
    *,
    output_size: int | tuple[int, int] | None = None,
    legacy_num_views: int = 2,
    video_root: str | Path | None = None,
) -> PhaseBankDecoder:
    """Build a uniform decoder while preserving legacy single-sequence banks."""

    modes = {video.metadata.get("decoder") for video in manifest}
    if modes == {None}:
        return ImageSequenceFrameDecoder(
            num_views=legacy_num_views,
            output_size=output_size,
        )
    if modes == {"multi_view_opencv"}:
        view_orders: set[tuple[str, ...]] = set()
        canonical_views: set[str] = set()
        for video in manifest:
            required_views = video.metadata.get("required_views")
            canonical_view = video.metadata.get("canonical_view", "primary")
            if not isinstance(required_views, list):
                raise ValueError("multi-view phase-bank videos must declare required_views")
            view_orders.add(tuple(required_views))
            canonical_views.add(str(canonical_view))
        if len(view_orders) != 1 or len(canonical_views) != 1:
            raise ValueError("multi-view decoder configuration must be uniform")
        return MultiViewOpenCVFrameDecoder(
            next(iter(view_orders)),
            canonical_view=next(iter(canonical_views)),
            output_size=output_size,
            video_root=video_root,
        )
    if modes != {"multi_view_image_sequence"}:
        raise ValueError("phase bank mixes unsupported or incompatible decoder modes")

    view_orders: set[tuple[str, ...]] = set()
    frame_patterns: set[str] = set()
    for video in manifest:
        required_views = video.metadata.get("required_views")
        frame_pattern = video.metadata.get("frame_pattern")
        if not isinstance(required_views, list):
            raise ValueError("multi-view phase-bank videos must declare required_views")
        if not isinstance(frame_pattern, str) or not frame_pattern:
            raise ValueError("multi-view phase-bank videos must declare frame_pattern")
        view_orders.add(tuple(required_views))
        frame_patterns.add(frame_pattern)
    if len(view_orders) != 1 or len(frame_patterns) != 1:
        raise ValueError("multi-view phase-bank decoder configuration must be uniform")
    return MultiViewImageSequenceFrameDecoder(
        next(iter(view_orders)),
        frame_pattern=next(iter(frame_patterns)),
        output_size=output_size,
    )
