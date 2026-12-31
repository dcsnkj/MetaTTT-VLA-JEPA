"""Map decoded-frame phase weights to V-JEPA temporal tubelet weights."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

TubeletReduction = Literal["mean", "any", "all"]


def frame_mask_to_token_mask(
    frame_mask: Tensor,
    tubelet_size: int,
    *,
    reduction: TubeletReduction = "mean",
    strict: bool = True,
) -> Tensor:
    """Aggregate frame-level phase weights into temporal tubelet weights.

    Args:
        frame_mask: Tensor shaped ``[..., num_frames]`` with values in ``[0, 1]``.
        tubelet_size: Number of consecutive decoded frames represented by one
            temporal token step.
        reduction: ``mean`` preserves soft boundary mass, ``any`` marks a tubelet
            when any frame is selected, and ``all`` requires every frame.
        strict: Require ``num_frames`` to be divisible by ``tubelet_size``.  When
            false, the final partial tubelet is zero-padded before aggregation.

    Returns:
        A floating tensor shaped ``[..., ceil(num_frames / tubelet_size)]``.

    ``mean`` is the MetaTTT default because a phase boundary can cut through a
    tubelet.  The returned fractional value then directly weights that token's loss.
    """

    if not isinstance(frame_mask, Tensor):
        raise TypeError("frame_mask must be a torch.Tensor")
    if frame_mask.ndim < 1 or frame_mask.shape[-1] == 0:
        raise ValueError("frame_mask must have a non-empty frame dimension")
    if not isinstance(tubelet_size, int) or tubelet_size <= 0:
        raise ValueError("tubelet_size must be a positive integer")
    if reduction not in {"mean", "any", "all"}:
        raise ValueError(f"unsupported reduction: {reduction}")

    mask = frame_mask.to(dtype=torch.float32) if not frame_mask.is_floating_point() else frame_mask
    if not torch.isfinite(mask).all():
        raise ValueError("frame_mask must contain only finite values")
    if ((mask < 0) | (mask > 1)).any():
        raise ValueError("frame_mask values must be in [0, 1]")

    remainder = mask.shape[-1] % tubelet_size
    if remainder:
        if strict:
            raise ValueError(
                f"{mask.shape[-1]} frames are not divisible by tubelet_size={tubelet_size}"
            )
        mask = F.pad(mask, (0, tubelet_size - remainder), value=0.0)

    grouped = mask.reshape(*mask.shape[:-1], -1, tubelet_size)
    if reduction == "mean":
        return grouped.mean(dim=-1)
    if reduction == "any":
        return grouped.amax(dim=-1)
    return grouped.amin(dim=-1)
