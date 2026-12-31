"""End-to-end transaction over a VLA-JEPA phase-token batch."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from metattt.adaptation.engine import AdaptationOutcome
from metattt.adaptation.phase_split import (
    PhaseMaskSplit,
    build_nonphase_token_mask,
    split_phase_token_mask,
)
from metattt.adaptation.runtime import VLAJEPATTTRuntime
from metattt.adaptation.validator import evaluate_adaptation
from metattt.schemas import PhaseTokenBatch


@dataclass(frozen=True, slots=True)
class VLAJEPAPhaseAdaptationResult:
    transaction: AdaptationOutcome
    phase_split: PhaseMaskSplit
    nonphase_mask: Tensor
    baseline_phase_loss: float
    baseline_nonphase_loss: float


@dataclass(frozen=True, slots=True)
class VLAJEPAHeldOutVideoAdaptationResult:
    """Transaction whose validation tokens come from disjoint source videos."""

    transaction: AdaptationOutcome
    train_mask: Tensor
    validation_phase_mask: Tensor
    validation_nonphase_mask: Tensor
    baseline_phase_loss: float
    baseline_nonphase_loss: float


def _wraps_runtime_model(model: nn.Module, runtime_model: nn.Module) -> bool:
    """Return whether ``model`` is the runtime model or a standard wrapper of it."""

    current = model
    visited: set[int] = set()
    while isinstance(current, nn.Module) and id(current) not in visited:
        if current is runtime_model:
            return True
        visited.add(id(current))
        wrapped = getattr(current, "module", None)
        if not isinstance(wrapped, nn.Module):
            break
        current = wrapped
    return False


def _world_loss(
    model: nn.Module,
    batch: PhaseTokenBatch,
    phase_token_mask: Tensor,
) -> Tensor:
    output: Any = model.forward(
        batch,
        phase_token_mask=phase_token_mask,
        retrieval_weight=batch.retrieval_weight,
    )
    if not isinstance(output, Mapping) or "wm_loss" not in output:
        raise ValueError("VLA-JEPA phase forward must return a mapping containing 'wm_loss'")
    loss = output["wm_loss"]
    if not isinstance(loss, Tensor) or loss.ndim != 0:
        raise ValueError("VLA-JEPA wm_loss must be a scalar tensor")
    return loss


def adapt_vla_jepa_phase_batch(
    runtime: VLAJEPATTTRuntime,
    model: nn.Module,
    batch: PhaseTokenBatch,
    *,
    episode_id: str,
    action_closure: Callable[[], Tensor],
    safety_violations_closure: Callable[[], int] | None = None,
) -> VLAJEPAPhaseAdaptationResult:
    """Adapt shared LoRA, validate held-out tokens/actions, then commit or roll back.

    ``action_closure`` must evaluate the same robot observation before and after
    adaptation; it must not use success labels or human-video action labels.
    The phase update itself remains video-only.
    """

    if not _wraps_runtime_model(model, runtime.adapters.model):
        raise ValueError(
            "runtime and phase adaptation must use the same raw or wrapped model"
        )
    runtime.state.activate_episode(episode_id)
    split_config = runtime.phase_split_config
    phase_split = split_phase_token_mask(
        batch.phase_token_mask,
        validation_fraction=split_config.validation_fraction,
        strategy=split_config.strategy,
        min_train_positions=split_config.min_train_positions,
        min_validation_positions=split_config.min_validation_positions,
    )
    nonphase_mask = build_nonphase_token_mask(batch.phase_token_mask)

    with torch.no_grad():
        baseline_phase = _world_loss(model, batch, phase_split.held_out_mask).detach()
        baseline_nonphase = _world_loss(model, batch, nonphase_mask).detach()
        baseline_action = action_closure()
        if not isinstance(baseline_action, Tensor):
            raise TypeError("action_closure must return a torch.Tensor")
        baseline_action = baseline_action.detach().clone()

    def validation_closure():
        with torch.no_grad():
            adapted_phase = _world_loss(model, batch, phase_split.held_out_mask)
            adapted_nonphase = _world_loss(model, batch, nonphase_mask)
            adapted_action = action_closure()
            if not isinstance(adapted_action, Tensor):
                raise TypeError("action_closure must return a torch.Tensor")
        safety_violations = (
            0 if safety_violations_closure is None else safety_violations_closure()
        )
        return evaluate_adaptation(
            baseline_phase_loss=baseline_phase,
            adapted_phase_loss=adapted_phase,
            baseline_nonphase_loss=baseline_nonphase,
            adapted_nonphase_loss=adapted_nonphase,
            baseline_action=baseline_action,
            adapted_action=adapted_action,
            safety_violations=safety_violations,
            config=runtime.validation_config,
        )

    transaction = runtime.engine.adapt(
        episode_id,
        loss_closure=lambda: _world_loss(model, batch, phase_split.train_mask),
        validation_closure=validation_closure,
    )
    return VLAJEPAPhaseAdaptationResult(
        transaction=transaction,
        phase_split=phase_split,
        nonphase_mask=nonphase_mask,
        baseline_phase_loss=float(baseline_phase.cpu()),
        baseline_nonphase_loss=float(baseline_nonphase.cpu()),
    )


def adapt_vla_jepa_condition_batches(
    runtime: VLAJEPATTTRuntime,
    model: nn.Module,
    train_batch: PhaseTokenBatch,
    validation_batch: PhaseTokenBatch,
    *,
    episode_id: str,
    action_closure: Callable[[], Tensor],
    safety_violations_closure: Callable[[], int] | None = None,
) -> VLAJEPAHeldOutVideoAdaptationResult:
    """Adapt on one condition and validate on disjoint correct-phase videos.

    The held-out-video protocol is required for condition-locked M5 controls.
    It permits the full-video condition to train on every future token while
    preserving leakage-free correct-phase and nonphase validation examples.
    Correct, wrong-phase, and matched-random conditions use the exact same
    training/validation video partition.
    """

    if not _wraps_runtime_model(model, runtime.adapters.model):
        raise ValueError(
            "runtime and condition adaptation must use the same raw or wrapped model"
        )
    train_ids = set(train_batch.video_id)
    validation_ids = set(validation_batch.video_id)
    overlap = train_ids & validation_ids
    if overlap:
        raise ValueError(
            "held-out-video validation requires disjoint source videos; "
            f"overlap={sorted(overlap)}"
        )
    if (train_batch.phase_token_mask.sum(dim=1) <= 0).any():
        raise ValueError("every training video must contain update-token mass")
    if (validation_batch.phase_token_mask.sum(dim=1) <= 0).any():
        raise ValueError("every validation video must contain correct-phase token mass")

    runtime.state.activate_episode(episode_id)
    validation_nonphase_mask = build_nonphase_token_mask(
        validation_batch.phase_token_mask
    )
    with torch.no_grad():
        baseline_phase = _world_loss(
            model, validation_batch, validation_batch.phase_token_mask
        ).detach()
        baseline_nonphase = _world_loss(
            model, validation_batch, validation_nonphase_mask
        ).detach()
        baseline_action = action_closure()
        if not isinstance(baseline_action, Tensor):
            raise TypeError("action_closure must return a torch.Tensor")
        baseline_action = baseline_action.detach().clone()

    def validation_closure():
        with torch.no_grad():
            adapted_phase = _world_loss(
                model, validation_batch, validation_batch.phase_token_mask
            )
            adapted_nonphase = _world_loss(
                model, validation_batch, validation_nonphase_mask
            )
            adapted_action = action_closure()
            if not isinstance(adapted_action, Tensor):
                raise TypeError("action_closure must return a torch.Tensor")
        safety_violations = (
            0 if safety_violations_closure is None else safety_violations_closure()
        )
        return evaluate_adaptation(
            baseline_phase_loss=baseline_phase,
            adapted_phase_loss=adapted_phase,
            baseline_nonphase_loss=baseline_nonphase,
            adapted_nonphase_loss=adapted_nonphase,
            baseline_action=baseline_action,
            adapted_action=adapted_action,
            safety_violations=safety_violations,
            config=runtime.validation_config,
        )

    transaction = runtime.engine.adapt(
        episode_id,
        loss_closure=lambda: _world_loss(
            model, train_batch, train_batch.phase_token_mask
        ),
        validation_closure=validation_closure,
    )
    return VLAJEPAHeldOutVideoAdaptationResult(
        transaction=transaction,
        train_mask=train_batch.phase_token_mask,
        validation_phase_mask=validation_batch.phase_token_mask,
        validation_nonphase_mask=validation_nonphase_mask,
        baseline_phase_loss=float(baseline_phase.cpu()),
        baseline_nonphase_loss=float(baseline_nonphase.cpu()),
    )
