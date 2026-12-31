"""Held-out and action-safety acceptance checks for adapter updates."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class ValidationConfig:
    min_phase_improvement: float = 0.0
    max_nonphase_degradation: float = 0.02
    max_action_drift: float = 0.10
    score_threshold: float | None = None
    nonphase_penalty: float = 1.0
    action_penalty: float = 1.0

    def __post_init__(self) -> None:
        finite_values = (
            self.min_phase_improvement,
            self.max_nonphase_degradation,
            self.max_action_drift,
            self.nonphase_penalty,
            self.action_penalty,
        )
        if not all(math.isfinite(value) for value in finite_values):
            raise ValueError("validation thresholds must be finite")
        if self.score_threshold is not None and not math.isfinite(self.score_threshold):
            raise ValueError("score_threshold must be finite when enabled")
        if self.min_phase_improvement < 0:
            raise ValueError("min_phase_improvement must be non-negative")
        if self.max_nonphase_degradation < 0 or self.max_action_drift < 0:
            raise ValueError("validation tolerances must be non-negative")
        if self.nonphase_penalty < 0 or self.action_penalty < 0:
            raise ValueError("validation penalties must be non-negative")


@dataclass(frozen=True, slots=True)
class ValidationDecision:
    accepted: bool
    reasons: tuple[str, ...]
    phase_improvement: float
    nonphase_degradation: float
    action_drift: float
    score: float


def require_disjoint_token_masks(train_mask: Tensor, held_out_mask: Tensor) -> None:
    """Reject validation leakage between update and held-out temporal tokens."""

    if train_mask.shape != held_out_mask.shape:
        raise ValueError("training and held-out masks must have the same shape")
    if train_mask.ndim != 2:
        raise ValueError("training and held-out masks must have shape [batch, time]")
    for name, mask in (("training", train_mask), ("held-out", held_out_mask)):
        if not torch.isfinite(mask).all():
            raise ValueError(f"{name} mask must contain only finite values")
        if ((mask < 0) | (mask > 1)).any():
            raise ValueError(f"{name} mask values must be in [0, 1]")
    if ((train_mask > 0) & (held_out_mask > 0)).any():
        raise ValueError("training and held-out token masks overlap")
    if (train_mask.sum(dim=1) <= 0).any():
        raise ValueError("each example must contain at least one training token")
    if (held_out_mask.sum(dim=1) <= 0).any():
        raise ValueError("each example must contain at least one held-out token")


def _as_finite_float(value: float | Tensor, name: str, reasons: list[str]) -> float:
    if isinstance(value, Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be scalar")
        result = float(value.detach().cpu())
    else:
        result = float(value)
    if not math.isfinite(result):
        reasons.append(f"{name} is NaN or Inf")
    return result


def evaluate_adaptation(
    *,
    baseline_phase_loss: float | Tensor,
    adapted_phase_loss: float | Tensor,
    baseline_nonphase_loss: float | Tensor,
    adapted_nonphase_loss: float | Tensor,
    baseline_action: Tensor,
    adapted_action: Tensor,
    safety_violations: int = 0,
    gradients_finite: bool = True,
    parameters_finite: bool = True,
    config: ValidationConfig = ValidationConfig(),
) -> ValidationDecision:
    """Apply all required held-out, drift and numerical safety gates."""

    if baseline_action.shape != adapted_action.shape:
        raise ValueError("baseline and adapted actions must have the same shape")
    if safety_violations < 0:
        raise ValueError("safety_violations must be non-negative")

    reasons: list[str] = []
    base_phase = _as_finite_float(baseline_phase_loss, "baseline phase loss", reasons)
    new_phase = _as_finite_float(adapted_phase_loss, "adapted phase loss", reasons)
    base_nonphase = _as_finite_float(
        baseline_nonphase_loss, "baseline nonphase loss", reasons
    )
    new_nonphase = _as_finite_float(
        adapted_nonphase_loss, "adapted nonphase loss", reasons
    )

    actions_finite = torch.isfinite(baseline_action).all() and torch.isfinite(adapted_action).all()
    if not actions_finite:
        reasons.append("actions contain NaN or Inf")
        action_drift = math.inf
    else:
        action_drift = float(
            (adapted_action.detach() - baseline_action.detach())
            .float()
            .square()
            .mean()
            .sqrt()
            .cpu()
        )

    phase_improvement = base_phase - new_phase
    nonphase_degradation = new_nonphase - base_nonphase
    if not math.isfinite(phase_improvement) or phase_improvement <= config.min_phase_improvement:
        reasons.append("held-out phase loss did not improve enough")
    if (
        not math.isfinite(nonphase_degradation)
        or nonphase_degradation > config.max_nonphase_degradation
    ):
        reasons.append("nonphase held-out loss degraded too much")
    if not math.isfinite(action_drift) or action_drift > config.max_action_drift:
        reasons.append("action drift exceeded the limit")
    if safety_violations:
        reasons.append("action safety constraints were violated")
    if not gradients_finite:
        reasons.append("gradients were not finite")
    if not parameters_finite:
        reasons.append("adapter parameters were not finite")

    score = (
        phase_improvement
        - config.nonphase_penalty * max(0.0, nonphase_degradation)
        - config.action_penalty * action_drift
    )
    if config.score_threshold is not None and (
        not math.isfinite(score) or score <= config.score_threshold
    ):
        reasons.append("validation score did not exceed the threshold")
    return ValidationDecision(
        accepted=not reasons,
        reasons=tuple(dict.fromkeys(reasons)),
        phase_improvement=phase_improvement,
        nonphase_degradation=nonphase_degradation,
        action_drift=action_drift,
        score=score,
    )
