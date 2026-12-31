"""Validated data contracts shared by MetaTTT modules.

The contracts deliberately do not depend on VLA-JEPA classes.  Thin adapters may
translate these records into an upstream backbone's input format.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor


def _as_string_tuple(values: Sequence[str], field_name: str) -> tuple[str, ...]:
    result = tuple(values)
    if any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"{field_name} must contain non-empty strings")
    return result


def _require_finite(tensor: Tensor, field_name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{field_name} must contain only finite values")


@dataclass(frozen=True, slots=True)
class FailureContext:
    """Evidence used to decide whether and where test-time adaptation is needed."""

    episode_id: str
    instruction: str
    recent_observations: Tensor
    phase_distribution: Tensor
    failure_type: str
    risk_score: float
    recent_actions: Tensor | None = None
    object_labels: tuple[str, ...] = ()
    action_semantics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.episode_id:
            raise ValueError("episode_id must be non-empty")
        if not self.instruction:
            raise ValueError("instruction must be non-empty")
        if not self.failure_type:
            raise ValueError("failure_type must be non-empty")
        if self.recent_observations.ndim < 1:
            raise ValueError("recent_observations must have a temporal dimension")
        if self.phase_distribution.ndim != 1 or self.phase_distribution.numel() == 0:
            raise ValueError("phase_distribution must be a non-empty 1D tensor")
        _require_finite(self.phase_distribution, "phase_distribution")
        if (self.phase_distribution < 0).any():
            raise ValueError("phase_distribution cannot contain negative probabilities")
        total = float(self.phase_distribution.sum().detach().cpu())
        if not math.isclose(total, 1.0, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError(f"phase_distribution must sum to 1, got {total}")
        if not math.isfinite(self.risk_score) or self.risk_score < 0:
            raise ValueError("risk_score must be finite and non-negative")
        if self.recent_actions is not None:
            _require_finite(self.recent_actions, "recent_actions")
        object.__setattr__(
            self, "object_labels", _as_string_tuple(self.object_labels, "object_labels")
        )
        object.__setattr__(
            self,
            "action_semantics",
            _as_string_tuple(self.action_semantics, "action_semantics"),
        )


@dataclass(frozen=True, slots=True)
class RetrievedPhaseExperience:
    """One retrieved video's context window and target-phase frame mask.

    ``frames`` uses ``[views, time, channels, height, width]``.  Context frames may
    have zero mask weight; they remain model inputs but do not enter the phase loss.
    """

    video_id: str
    frames: Tensor
    phase_frame_mask: Tensor
    phase_name: str
    phase_confidence: float
    retrieval_score: float
    instruction: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.video_id:
            raise ValueError("video_id must be non-empty")
        if not self.phase_name:
            raise ValueError("phase_name must be non-empty")
        if not self.instruction:
            raise ValueError("instruction must be non-empty")
        if self.frames.ndim != 5:
            raise ValueError(
                "frames must have shape [views, time, channels, height, width]"
            )
        if self.phase_frame_mask.ndim != 1:
            raise ValueError("phase_frame_mask must be a 1D tensor")
        if self.phase_frame_mask.shape[0] != self.frames.shape[1]:
            raise ValueError("phase_frame_mask length must match the frame time dimension")
        _require_finite(self.phase_frame_mask, "phase_frame_mask")
        if ((self.phase_frame_mask < 0) | (self.phase_frame_mask > 1)).any():
            raise ValueError("phase_frame_mask values must be in [0, 1]")
        if not 0 <= self.phase_confidence <= 1 or not math.isfinite(self.phase_confidence):
            raise ValueError("phase_confidence must be finite and in [0, 1]")
        if not math.isfinite(self.retrieval_score):
            raise ValueError("retrieval_score must be finite")


@dataclass(frozen=True, slots=True)
class PhaseTokenBatch:
    """Backbone-ready video batch paired with temporal target-token weights."""

    video: Tensor
    phase_token_mask: Tensor
    retrieval_weight: Tensor
    lang: tuple[str, ...]
    video_id: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.video.ndim != 6:
            raise ValueError("video must have shape [batch, views, time, channels, height, width]")
        batch_size = self.video.shape[0]
        if self.phase_token_mask.ndim != 2 or self.phase_token_mask.shape[0] != batch_size:
            raise ValueError("phase_token_mask must have shape [batch, target_time]")
        if self.retrieval_weight.shape != (batch_size,):
            raise ValueError("retrieval_weight must have shape [batch]")
        _require_finite(self.phase_token_mask, "phase_token_mask")
        _require_finite(self.retrieval_weight, "retrieval_weight")
        if ((self.phase_token_mask < 0) | (self.phase_token_mask > 1)).any():
            raise ValueError("phase_token_mask values must be in [0, 1]")
        if (self.retrieval_weight < 0).any() or self.retrieval_weight.sum() <= 0:
            raise ValueError("retrieval_weight must be non-negative with positive total mass")
        object.__setattr__(self, "lang", _as_string_tuple(self.lang, "lang"))
        object.__setattr__(self, "video_id", _as_string_tuple(self.video_id, "video_id"))
        if len(self.lang) != batch_size or len(self.video_id) != batch_size:
            raise ValueError("lang and video_id lengths must match the batch size")
