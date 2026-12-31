"""Leakage-safe temporal splits for phase-token adaptation validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from metattt.adaptation.validator import require_disjoint_token_masks

PhaseSplitStrategy = Literal["tail", "uniform"]


@dataclass(frozen=True, slots=True)
class PhaseSplitConfig:
    validation_fraction: float = 0.25
    strategy: PhaseSplitStrategy = "uniform"
    min_train_positions: int = 1
    min_validation_positions: int = 1

    def __post_init__(self) -> None:
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in (0, 1)")
        if self.strategy not in {"tail", "uniform"}:
            raise ValueError(f"unsupported phase split strategy: {self.strategy}")
        if self.min_train_positions <= 0 or self.min_validation_positions <= 0:
            raise ValueError("minimum split positions must be positive")


@dataclass(frozen=True, slots=True)
class PhaseMaskSplit:
    train_mask: Tensor
    held_out_mask: Tensor

    def __post_init__(self) -> None:
        require_disjoint_token_masks(self.train_mask, self.held_out_mask)


def split_phase_token_mask(
    phase_token_mask: Tensor,
    *,
    validation_fraction: float = 0.25,
    strategy: PhaseSplitStrategy = "uniform",
    min_train_positions: int = 1,
    min_validation_positions: int = 1,
) -> PhaseMaskSplit:
    """Partition selected temporal positions while preserving their soft mass.

    A position belongs wholly to either update or validation, so soft boundary
    weights are never reused on both sides. Videos with too few selected
    temporal positions fail explicitly; callers must retrieve another video or
    decode a longer phase window instead of validating on training tokens.
    """

    if phase_token_mask.ndim != 2:
        raise ValueError("phase_token_mask must have shape [batch, time]")
    if not torch.isfinite(phase_token_mask).all():
        raise ValueError("phase_token_mask must contain only finite values")
    if ((phase_token_mask < 0) | (phase_token_mask > 1)).any():
        raise ValueError("phase_token_mask values must be in [0, 1]")
    PhaseSplitConfig(
        validation_fraction=validation_fraction,
        strategy=strategy,
        min_train_positions=min_train_positions,
        min_validation_positions=min_validation_positions,
    )

    train_mask = phase_token_mask.clone()
    held_out_mask = torch.zeros_like(phase_token_mask)
    required = min_train_positions + min_validation_positions
    for batch_index in range(phase_token_mask.shape[0]):
        selected = (phase_token_mask[batch_index] > 0).nonzero(
            as_tuple=False
        ).flatten()
        count = selected.numel()
        if count < required:
            raise ValueError(
                f"batch index {batch_index} has {count} selected temporal positions; "
                f"at least {required} are required for a leakage-safe split"
            )

        validation_count = round(count * validation_fraction)
        validation_count = max(min_validation_positions, validation_count)
        validation_count = min(validation_count, count - min_train_positions)
        if strategy == "tail":
            validation_indices = selected[-validation_count:]
        else:
            # Quantile midpoints spread held-out positions across the phase and
            # are unique because validation_count never exceeds count.
            ranks = torch.floor(
                (torch.arange(validation_count, device=selected.device) + 0.5)
                * count
                / validation_count
            ).long()
            validation_indices = selected[ranks]

        held_out_mask[batch_index, validation_indices] = phase_token_mask[
            batch_index, validation_indices
        ]
        train_mask[batch_index, validation_indices] = 0

    split = PhaseMaskSplit(train_mask=train_mask, held_out_mask=held_out_mask)
    if not torch.equal(split.train_mask + split.held_out_mask, phase_token_mask):
        raise RuntimeError("phase split did not preserve the source mask exactly")
    return split


def build_nonphase_token_mask(phase_token_mask: Tensor) -> Tensor:
    """Select only exact zero-mass context positions for nonphase validation."""

    if phase_token_mask.ndim != 2:
        raise ValueError("phase_token_mask must have shape [batch, time]")
    if not torch.isfinite(phase_token_mask).all():
        raise ValueError("phase_token_mask must contain only finite values")
    if ((phase_token_mask < 0) | (phase_token_mask > 1)).any():
        raise ValueError("phase_token_mask values must be in [0, 1]")
    nonphase = (phase_token_mask == 0).to(dtype=phase_token_mask.dtype)
    empty = nonphase.sum(dim=1) <= 0
    if empty.any():
        indices = empty.nonzero(as_tuple=False).flatten().tolist()
        raise ValueError(f"no exact nonphase positions for batch indices {indices}")
    return nonphase
