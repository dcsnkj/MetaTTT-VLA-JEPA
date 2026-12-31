"""Independent optimizer and bounded update loop for MetaTTT."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW, Optimizer

from metattt.adaptation.lora import LoRAAdapterManager


class NonFiniteAdaptationError(RuntimeError):
    """Raised before unsafe adapter parameters can be committed."""


class TTTStepBackend(Protocol):
    """Backend-specific primitives for one bounded TTT optimizer step.

    Accelerate and DeepSpeed do not expose the same stepping contract.  In
    particular, Accelerate's DeepSpeed ``backward`` helper also steps the
    engine.  Keeping these four operations explicit lets the transaction
    inspect gradients before any parameter update and prevents an offline
    scheduler from being advanced by a TTT step.
    """

    def zero_grad(self) -> None: ...

    def backward(self, loss: Tensor) -> None: ...

    def validate_and_clip_gradients(
        self,
        parameters: Sequence[torch.nn.Parameter],
        max_norm: float,
    ) -> Tensor: ...

    def step(self) -> None: ...


class TorchTTTStepBackend:
    """Native PyTorch stepping used by the raw-model runtime."""

    def __init__(self, optimizer: Optimizer) -> None:
        self.optimizer = optimizer

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def backward(self, loss: Tensor) -> None:
        loss.backward()

    def validate_and_clip_gradients(
        self,
        parameters: Sequence[torch.nn.Parameter],
        max_norm: float,
    ) -> Tensor:
        gradients = [
            parameter.grad for parameter in parameters if parameter.grad is not None
        ]
        if not gradients:
            raise RuntimeError("TTT loss has no gradient path to the LoRA whitelist")
        if not all(torch.isfinite(gradient).all() for gradient in gradients):
            raise NonFiniteAdaptationError("TTT gradients contain NaN or Inf")
        return clip_grad_norm_(parameters, max_norm)

    def step(self) -> None:
        self.optimizer.step()


@dataclass(frozen=True, slots=True)
class TTTOptimizerConfig:
    learning_rate: float = 1e-5
    max_steps: int = 3
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    drift_weight: float = 1e-3

    def __post_init__(self) -> None:
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not isinstance(self.max_steps, int) or self.max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if not math.isfinite(self.drift_weight) or self.drift_weight < 0:
            raise ValueError("drift_weight must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class TTTStepMetrics:
    step: int
    task_loss: float
    drift_loss: float
    total_loss: float
    gradient_norm: float


@dataclass(frozen=True, slots=True)
class TTTStepSummary:
    steps: tuple[TTTStepMetrics, ...]


def build_ttt_optimizer(
    adapters: LoRAAdapterManager,
    config: TTTOptimizerConfig,
) -> Optimizer:
    """Build an optimizer that contains exactly the adapter whitelist."""

    adapters.assert_only_adapters_trainable()
    return AdamW(
        adapters.adapter_parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def _finite_scalar(value: Tensor, name: str) -> None:
    if value.ndim != 0:
        raise ValueError(f"{name} must be a scalar tensor")
    if not torch.isfinite(value):
        raise NonFiniteAdaptationError(f"{name} is NaN or Inf")


def run_ttt_steps(
    loss_closure: Callable[[], Tensor],
    *,
    adapters: LoRAAdapterManager,
    optimizer: Optimizer,
    config: TTTOptimizerConfig,
    reference_state: Mapping[str, Tensor],
    step_backend: TTTStepBackend | None = None,
) -> TTTStepSummary:
    """Run a small, clipped update budget without touching any offline scheduler."""

    adapters.assert_only_adapters_trainable()
    backend = step_backend or TorchTTTStepBackend(optimizer)
    metrics: list[TTTStepMetrics] = []
    parameters = adapters.adapter_parameters()
    for step in range(config.max_steps):
        backend.zero_grad()
        task_loss = loss_closure()
        if not isinstance(task_loss, Tensor):
            raise TypeError("loss_closure must return a torch.Tensor")
        _finite_scalar(task_loss, "TTT task loss")
        drift_loss = adapters.normalized_drift_l2(reference_state)
        _finite_scalar(drift_loss, "LoRA drift loss")
        total_loss = task_loss + config.drift_weight * drift_loss
        _finite_scalar(total_loss, "TTT total loss")
        backend.backward(total_loss)

        gradient_norm = backend.validate_and_clip_gradients(
            parameters, config.max_grad_norm
        )
        if not isinstance(gradient_norm, Tensor):
            gradient_norm = torch.as_tensor(
                gradient_norm,
                device=parameters[0].device,
                dtype=torch.float32,
            )
        if not torch.isfinite(gradient_norm):
            raise NonFiniteAdaptationError("TTT gradient norm is NaN or Inf")
        backend.step()
        if not all(torch.isfinite(parameter).all() for parameter in parameters):
            raise NonFiniteAdaptationError("TTT adapter parameters contain NaN or Inf")

        metrics.append(
            TTTStepMetrics(
                step=step + 1,
                task_loss=float(task_loss.detach().cpu()),
                drift_loss=float(drift_loss.detach().cpu()),
                total_loss=float(total_loss.detach().cpu()),
                gradient_norm=float(gradient_norm.detach().cpu()),
            )
        )
    return TTTStepSummary(steps=tuple(metrics))
