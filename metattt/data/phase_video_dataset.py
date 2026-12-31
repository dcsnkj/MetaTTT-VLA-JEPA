"""Decode selected phase windows and collate them for future-latent TTT."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset

from metattt.data.phase_window import (
    PhaseWindowConfig,
    plan_full_video_window,
    plan_phase_window,
)
from metattt.localization import frame_mask_to_token_mask
from metattt.memory import PhaseManifest
from metattt.schemas import PhaseTokenBatch, RetrievedPhaseExperience

VideoDecoder = Callable[[str, tuple[int, ...]], Tensor]
RetrievalWeightMode = Literal["uniform", "softmax_score"]
EmptyTargetPolicy = Literal["error", "allow"]
VideoSamplingScope = Literal["phase_window", "full_video"]


@dataclass(frozen=True, slots=True)
class PhaseSelection:
    """A video-level retrieval result plus its within-video phase choice."""

    video_id: str
    phase_name: str
    span_index: int = 0
    retrieval_score: float = 0.0

    def __post_init__(self) -> None:
        if not self.video_id or not self.phase_name:
            raise ValueError("video_id and phase_name must be non-empty")
        if not isinstance(self.span_index, int) or self.span_index < 0:
            raise ValueError("span_index must be a non-negative integer")
        if not math.isfinite(self.retrieval_score):
            raise ValueError("retrieval_score must be finite")


class PhaseVideoDataset(Dataset[RetrievedPhaseExperience]):
    """Dataset over already retrieved videos; it never requires action labels."""

    def __init__(
        self,
        manifest: PhaseManifest,
        selections: Sequence[PhaseSelection],
        decoder: VideoDecoder,
        window_config: PhaseWindowConfig,
        *,
        sampling_scope: VideoSamplingScope = "phase_window",
    ) -> None:
        self.manifest = manifest
        self.selections = tuple(selections)
        self.decoder = decoder
        self.window_config = window_config
        self.sampling_scope = sampling_scope
        if not self.selections:
            raise ValueError("selections must contain at least one retrieved video")
        if self.sampling_scope not in {"phase_window", "full_video"}:
            raise ValueError(f"unsupported sampling_scope: {self.sampling_scope}")

        # Validate missing videos/phases eagerly instead of failing mid-adaptation.
        for selection in self.selections:
            video = self.manifest[selection.video_id]
            # Even the full-video control is conditioned on the same retrieved
            # videos and therefore must reference a real diagnosed-phase span.
            plan_phase_window(
                video,
                selection.phase_name,
                self.window_config,
                span_index=selection.span_index,
            )

    def __len__(self) -> int:
        return len(self.selections)

    def __getitem__(self, index: int) -> RetrievedPhaseExperience:
        selection = self.selections[index]
        video = self.manifest[selection.video_id]
        phase_plan = plan_phase_window(
            video,
            selection.phase_name,
            self.window_config,
            span_index=selection.span_index,
        )
        if self.sampling_scope == "phase_window":
            original_frame_indices = phase_plan.original_frame_indices
            phase_frame_weights = phase_plan.phase_frame_weights
            original_to_decoded = phase_plan.original_to_decoded
        else:
            full_plan = plan_full_video_window(
                video,
                num_frames=self.window_config.num_frames,
                short_video_policy=self.window_config.short_video_policy,
            )
            original_frame_indices = full_plan.original_frame_indices
            phase_frame_weights = (1.0,) * len(original_frame_indices)
            original_to_decoded = full_plan.original_to_decoded

        frames = self.decoder(video.video_path, original_frame_indices)
        if not isinstance(frames, Tensor):
            frames = torch.as_tensor(frames)
        if frames.ndim == 4:
            frames = frames.unsqueeze(0)
        if frames.ndim != 5:
            raise ValueError(
                "decoder must return [time, channels, height, width] or "
                "[views, time, channels, height, width]"
            )
        if frames.shape[1] != len(original_frame_indices):
            raise ValueError(
                f"decoder returned {frames.shape[1]} frames, expected "
                f"{len(original_frame_indices)}"
            )

        return RetrievedPhaseExperience(
            video_id=video.video_id,
            frames=frames,
            phase_frame_mask=torch.tensor(phase_frame_weights, dtype=torch.float32),
            phase_name=selection.phase_name,
            phase_confidence=phase_plan.span.confidence,
            retrieval_score=selection.retrieval_score,
            instruction=video.instruction,
            metadata={
                **dict(video.metadata),
                **dict(phase_plan.span.metadata),
                "video_path": video.video_path,
                "span_index": selection.span_index,
                "phase_start_frame": phase_plan.span.start_frame,
                "phase_end_frame": phase_plan.span.end_frame,
                "sampling_scope": self.sampling_scope,
                "sampled_original_frames": original_frame_indices,
                "original_to_decoded": original_to_decoded,
            },
        )


class PhaseVideoCollator:
    """Create ``[B,V,T,C,H,W]`` videos and future-step phase masks."""

    def __init__(
        self,
        tubelet_size: int,
        *,
        reduction: Literal["mean", "any", "all"] = "mean",
        strict_tubelets: bool = True,
        drop_first_encoded_step: bool = True,
        retrieval_weight_mode: RetrievalWeightMode = "uniform",
        empty_target: EmptyTargetPolicy = "error",
    ) -> None:
        if not isinstance(tubelet_size, int) or tubelet_size <= 0:
            raise ValueError("tubelet_size must be a positive integer")
        if retrieval_weight_mode not in {"uniform", "softmax_score"}:
            raise ValueError(f"unsupported retrieval_weight_mode: {retrieval_weight_mode}")
        if empty_target not in {"error", "allow"}:
            raise ValueError(f"unsupported empty_target policy: {empty_target}")
        self.tubelet_size = tubelet_size
        self.reduction = reduction
        self.strict_tubelets = strict_tubelets
        self.drop_first_encoded_step = drop_first_encoded_step
        self.retrieval_weight_mode = retrieval_weight_mode
        self.empty_target = empty_target

    def __call__(self, batch: Sequence[RetrievedPhaseExperience]) -> PhaseTokenBatch:
        if not batch:
            raise ValueError("cannot collate an empty batch")
        frame_shapes = {tuple(item.frames.shape) for item in batch}
        if len(frame_shapes) != 1:
            raise ValueError("all decoded videos must have the same [V,T,C,H,W] shape")

        video = torch.stack([item.frames for item in batch], dim=0)
        frame_mask = torch.stack([item.phase_frame_mask for item in batch], dim=0)
        token_mask = frame_mask_to_token_mask(
            frame_mask,
            self.tubelet_size,
            reduction=self.reduction,
            strict=self.strict_tubelets,
        )
        if self.drop_first_encoded_step:
            if token_mask.shape[1] <= 1:
                raise ValueError("at least two encoded temporal steps are required")
            token_mask = token_mask[:, 1:]

        empty = token_mask.sum(dim=1) <= 0
        if self.empty_target == "error" and empty.any():
            indices = empty.nonzero(as_tuple=False).flatten().tolist()
            raise ValueError(
                f"target phase disappears after tubelet alignment for batch indices {indices}"
            )

        if self.retrieval_weight_mode == "uniform":
            retrieval_weight = torch.ones(len(batch), dtype=torch.float32)
        else:
            scores = torch.tensor([item.retrieval_score for item in batch], dtype=torch.float32)
            retrieval_weight = torch.softmax(scores, dim=0)

        return PhaseTokenBatch(
            video=video,
            phase_token_mask=token_mask,
            retrieval_weight=retrieval_weight,
            lang=tuple(item.instruction for item in batch),
            video_id=tuple(item.video_id for item in batch),
        )
