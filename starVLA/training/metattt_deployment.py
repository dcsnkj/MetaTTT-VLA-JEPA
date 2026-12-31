"""Thin VLA-JEPA deployment entry point for MetaTTT adaptation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from torch import Tensor, nn

from metattt.adaptation import (
    PreparedVLAJEPATTTRuntime,
    VLAJEPAPhaseAdaptationResult,
    adapt_vla_jepa_phase_batch,
    build_vla_jepa_ttt_runtime,
    prepare_vla_jepa_ttt_runtime,
)
from metattt.schemas import PhaseTokenBatch


@dataclass(frozen=True, slots=True)
class MetaTTTDeployment:
    """Own the dedicated distributed runtime used during robot deployment.

    Build this only after loading the pretrained VLA-JEPA checkpoint and before
    any DDP/Accelerate/DeepSpeed wrapping.  The supplied Accelerator must be
    dedicated to TTT; the offline optimizer and scheduler are intentionally not
    accepted by this API.
    """

    prepared: PreparedVLAJEPATTTRuntime

    @classmethod
    def prepare(
        cls,
        *,
        model: nn.Module,
        config: Any,
        accelerator: Any,
        phase_dataloader: Any,
    ) -> "MetaTTTDeployment":
        runtime = build_vla_jepa_ttt_runtime(model, config)
        prepared = prepare_vla_jepa_ttt_runtime(
            accelerator,
            model,
            runtime,
            phase_dataloader,
        )
        return cls(prepared=prepared)

    @property
    def model(self) -> nn.Module:
        return self.prepared.model

    def adapt_on_phase_tokens(
        self,
        batch: PhaseTokenBatch,
        *,
        episode_id: str,
        action_closure: Callable[[], Tensor],
        safety_violations_closure: Callable[[], int] | None = None,
    ) -> VLAJEPAPhaseAdaptationResult:
        return adapt_vla_jepa_phase_batch(
            self.prepared.runtime,
            self.prepared.model,
            batch,
            episode_id=episode_id,
            action_closure=action_closure,
            safety_violations_closure=safety_violations_closure,
        )

    def reset_episode(self, episode_id: str | None = None) -> None:
        """Restore baseline LoRA and optimizer state at an episode boundary."""

        self.prepared.runtime.state.reset_episode(episode_id)

    def detach_state(self) -> None:
        self.prepared.runtime.state.detach_state()
