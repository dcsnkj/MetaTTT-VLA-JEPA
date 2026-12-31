"""Failure-phase masked future-latent objective."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

EmptyMaskPolicy = Literal["error", "ignore"]


@dataclass(frozen=True, slots=True)
class MaskedJEPALossOutput:
    """Loss and diagnostics needed by adaptation validation and ablations."""

    loss: Tensor
    phase_loss_per_video: Tensor
    full_loss: Tensor
    full_loss_per_video: Tensor
    normalized_video_weight: Tensor
    selected_temporal_mass: Tensor
    valid_video_mask: Tensor


def phase_masked_jepa_l1_loss(
    prediction: Tensor,
    target: Tensor,
    phase_token_mask: Tensor,
    *,
    retrieval_weight: Tensor | None = None,
    empty_mask: EmptyMaskPolicy = "error",
    eps: float = 1e-8,
) -> MaskedJEPALossOutput:
    """Compute a per-video normalized temporal-phase JEPA L1 objective.

    ``prediction`` and ``target`` must be restored to ``[B, T, N, D]`` before
    calling this function.  ``phase_token_mask`` is ``[B, T]`` and may be binary
    or soft.  Each video is normalized by its own selected temporal mass before
    videos are combined, so long phases cannot dominate merely by containing more
    tokens.  The target is detached here as a second line of defense in addition
    to running the target encoder under ``no_grad``.

    Retrieval weights are treated as fixed metadata and normalized across valid
    videos.  Uniform weighting is used when none are supplied.
    """

    if prediction.ndim != 4:
        raise ValueError("prediction must have shape [batch, time, spatial, dim]")
    if target.shape != prediction.shape:
        raise ValueError(
            f"target shape {tuple(target.shape)} does not match prediction "
            f"shape {tuple(prediction.shape)}"
        )

    batch_size, temporal_steps, spatial_tokens, embed_dim = prediction.shape
    if phase_token_mask.shape != (batch_size, temporal_steps):
        raise ValueError(
            "phase_token_mask must have shape [batch, time] matching prediction"
        )
    if empty_mask not in {"error", "ignore"}:
        raise ValueError(f"unsupported empty_mask policy: {empty_mask}")
    if eps <= 0:
        raise ValueError("eps must be positive")

    mask = phase_token_mask.to(device=prediction.device, dtype=prediction.dtype)
    if not torch.isfinite(mask).all():
        raise ValueError("phase_token_mask must contain only finite values")
    if ((mask < 0) | (mask > 1)).any():
        raise ValueError("phase_token_mask values must be in [0, 1]")

    absolute_error = (prediction - target.detach()).abs()
    selected_temporal_mass = mask.sum(dim=1)
    denominator = selected_temporal_mass * spatial_tokens * embed_dim
    valid_video_mask = denominator > eps

    if empty_mask == "error" and not valid_video_mask.all():
        invalid = (~valid_video_mask).nonzero(as_tuple=False).flatten().tolist()
        raise ValueError(f"phase_token_mask is empty for batch indices {invalid}")

    weighted_error = absolute_error * mask[:, :, None, None]
    numerator = weighted_error.sum(dim=(1, 2, 3))
    safe_denominator = denominator.clamp_min(eps)
    phase_loss_per_video = numerator / safe_denominator
    phase_loss_per_video = torch.where(
        valid_video_mask, phase_loss_per_video, torch.zeros_like(phase_loss_per_video)
    )
    if retrieval_weight is None:
        video_weight = torch.ones(batch_size, device=prediction.device, dtype=prediction.dtype)
    else:
        if retrieval_weight.shape != (batch_size,):
            raise ValueError("retrieval_weight must have shape [batch]")
        video_weight = retrieval_weight.detach().to(
            device=prediction.device, dtype=prediction.dtype
        )
        if not torch.isfinite(video_weight).all():
            raise ValueError("retrieval_weight must contain only finite values")
        if (video_weight < 0).any():
            raise ValueError("retrieval_weight cannot contain negative values")

    video_weight = video_weight * valid_video_mask.to(dtype=prediction.dtype)
    total_video_weight = video_weight.sum()
    if total_video_weight <= eps:
        raise ValueError("no valid video has positive retrieval weight")
    normalized_video_weight = video_weight / total_video_weight

    full_loss_per_video = absolute_error.mean(dim=(1, 2, 3))
    loss = (phase_loss_per_video * normalized_video_weight).sum()
    full_loss = (full_loss_per_video * normalized_video_weight).sum()

    return MaskedJEPALossOutput(
        loss=loss,
        phase_loss_per_video=phase_loss_per_video,
        full_loss=full_loss,
        full_loss_per_video=full_loss_per_video,
        normalized_video_weight=normalized_video_weight,
        selected_temporal_mass=selected_temporal_mass,
        valid_video_mask=valid_video_mask,
    )
