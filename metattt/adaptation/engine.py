"""Transactional orchestration of a bounded MetaTTT update."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from torch import Tensor
from torch.optim import Optimizer

from metattt.adaptation.lora import LoRAAdapterManager
from metattt.adaptation.optimizer import (
    NonFiniteAdaptationError,
    TTTOptimizerConfig,
    TTTStepBackend,
    TTTStepSummary,
    run_ttt_steps,
)
from metattt.adaptation.state import AdapterStateManager
from metattt.adaptation.validator import ValidationDecision


@dataclass(frozen=True, slots=True)
class AdaptationOutcome:
    committed: bool
    rolled_back: bool
    step_summary: TTTStepSummary | None
    validation: ValidationDecision | None
    failure_reason: str | None = None


class PhaseTTTAdapter:
    """Run update, validation and commit/rollback as one safe transaction."""

    def __init__(
        self,
        adapters: LoRAAdapterManager,
        optimizer: Optimizer,
        state: AdapterStateManager,
        config: TTTOptimizerConfig,
        step_backend: TTTStepBackend | None = None,
    ) -> None:
        if state.adapters is not adapters or state.optimizer is not optimizer:
            raise ValueError("state manager must own the same adapters and optimizer")
        self.adapters = adapters
        self.optimizer = optimizer
        self.state = state
        self.config = config
        self.step_backend = step_backend

    def adapt(
        self,
        episode_id: str,
        *,
        loss_closure: Callable[[], Tensor],
        validation_closure: Callable[[], ValidationDecision],
    ) -> AdaptationOutcome:
        self.state.activate_episode(episode_id)
        self.state.snapshot()
        reference_state = self.state.pending_adapter_state()
        try:
            step_summary = run_ttt_steps(
                loss_closure,
                adapters=self.adapters,
                optimizer=self.optimizer,
                config=self.config,
                reference_state=reference_state,
                step_backend=self.step_backend,
            )
        except NonFiniteAdaptationError as error:
            self.state.rollback()
            return AdaptationOutcome(
                committed=False,
                rolled_back=True,
                step_summary=None,
                validation=None,
                failure_reason=str(error),
            )
        except Exception:
            self.state.rollback()
            raise

        try:
            validation = validation_closure()
        except Exception:
            self.state.rollback()
            raise
        if validation.accepted:
            self.state.commit()
            return AdaptationOutcome(
                committed=True,
                rolled_back=False,
                step_summary=step_summary,
                validation=validation,
            )

        self.state.rollback()
        return AdaptationOutcome(
            committed=False,
            rolled_back=True,
            step_summary=step_summary,
            validation=validation,
            failure_reason="; ".join(validation.reasons),
        )
