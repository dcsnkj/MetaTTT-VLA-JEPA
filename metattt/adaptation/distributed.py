"""Accelerate and DeepSpeed lifecycle support for phase-token TTT."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from metattt.adaptation.optimizer import NonFiniteAdaptationError, TTTStepBackend
from metattt.adaptation.runtime import (
    VLAJEPATTTRuntime,
    rebind_vla_jepa_ttt_optimizer,
)


def _distributed_type_name(accelerator: Any) -> str:
    distributed_type = getattr(accelerator, "distributed_type", "NO")
    name = getattr(distributed_type, "name", str(distributed_type))
    return name.rsplit(".", 1)[-1].upper()


def _gradient_norm(parameters: tuple[nn.Parameter, ...]) -> Tensor:
    gradients = [
        parameter.grad.detach().float()
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not gradients:
        return torch.tensor(math.nan, device=parameters[0].device)
    squared = torch.stack([gradient.square().sum() for gradient in gradients]).sum()
    return squared.sqrt()


def _unwrap_known_model(
    accelerator: Any,
    prepared_model: nn.Module,
    expected_raw_model: nn.Module,
) -> nn.Module:
    """Prefer identity/module-chain checks before optional backend imports.

    Accelerate's generic unwrap helper imports every installed distributed
    backend for type checks.  A broken optional DeepSpeed installation should
    not prevent a plain single-process or DDP MetaTTT run from confirming the
    model it just wrapped.
    """

    current: Any = prepared_model
    visited: set[int] = set()
    while isinstance(current, nn.Module) and id(current) not in visited:
        if current is expected_raw_model:
            return expected_raw_model
        visited.add(id(current))
        next_model = getattr(current, "module", None)
        if next_model is None:
            next_model = getattr(current, "_orig_mod", None)
        current = next_model

    raw_model = accelerator.unwrap_model(prepared_model)
    if raw_model is not expected_raw_model:
        raise RuntimeError("prepared model did not unwrap to the LoRA-injected model")
    return raw_model


class _AccelerateTTTStepBackend(TTTStepBackend):
    def __init__(self, accelerator: Any, optimizer: Optimizer) -> None:
        self.accelerator = accelerator
        self.optimizer = optimizer

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def backward(self, loss: Tensor) -> None:
        self.accelerator.backward(loss)

    def validate_and_clip_gradients(
        self,
        parameters: tuple[nn.Parameter, ...],
        max_norm: float,
    ) -> Tensor:
        gradients = [
            parameter.grad for parameter in parameters if parameter.grad is not None
        ]
        if not gradients:
            raise RuntimeError("TTT loss has no gradient path to the LoRA whitelist")
        if not all(torch.isfinite(gradient).all() for gradient in gradients):
            raise NonFiniteAdaptationError("TTT gradients contain NaN or Inf")
        return self.accelerator.clip_grad_norm_(parameters, max_norm)

    def step(self) -> None:
        self.optimizer.step()


class _DeepSpeedTTTStepBackend(TTTStepBackend):
    """Drive a TTT-only DeepSpeed engine without an offline scheduler.

    Accelerate's public ``backward`` combines ``engine.backward`` and
    ``engine.step`` under DeepSpeed.  We call the engine operations separately
    so gradients can be checked before the update and rollback remains
    transactional.  DeepSpeed applies the configured clipping during step.
    """

    def __init__(self, engine: nn.Module) -> None:
        self.engine = engine

    def zero_grad(self) -> None:
        zero_grad = getattr(self.engine, "zero_grad", None)
        if callable(zero_grad):
            zero_grad()
            return
        optimizer = getattr(self.engine, "optimizer", None)
        if optimizer is None:
            raise RuntimeError("DeepSpeed TTT engine has no optimizer")
        optimizer.zero_grad(set_to_none=True)

    def backward(self, loss: Tensor) -> None:
        backward = getattr(self.engine, "backward", None)
        if not callable(backward):
            raise RuntimeError("DeepSpeed TTT engine does not expose backward")
        backward(loss)

    def validate_and_clip_gradients(
        self,
        parameters: tuple[nn.Parameter, ...],
        max_norm: float,
    ) -> Tensor:
        del max_norm
        gradients = [
            parameter.grad for parameter in parameters if parameter.grad is not None
        ]
        if gradients:
            if not all(torch.isfinite(gradient).all() for gradient in gradients):
                raise NonFiniteAdaptationError("TTT gradients contain NaN or Inf")
            return _gradient_norm(parameters)

        optimizer = getattr(self.engine, "optimizer", None)
        partitioned_norm = getattr(optimizer, "scaled_global_norm", None)
        if not callable(partitioned_norm):
            raise RuntimeError(
                "DeepSpeed produced neither parameter nor ZeRO-partitioned gradients"
            )
        norm = partitioned_norm()
        if not isinstance(norm, Tensor):
            norm = torch.as_tensor(
                norm,
                device=parameters[0].device,
                dtype=torch.float32,
            )
        if not torch.isfinite(norm):
            raise NonFiniteAdaptationError(
                "DeepSpeed TTT gradients contain NaN or Inf"
            )
        return norm

    def step(self) -> None:
        step = getattr(self.engine, "step", None)
        if not callable(step):
            raise RuntimeError("DeepSpeed TTT engine does not expose step")
        step()
        optimizer = getattr(self.engine, "optimizer", None)
        if bool(getattr(optimizer, "overflow", False)):
            raise NonFiniteAdaptationError(
                "DeepSpeed skipped the TTT update because of gradient overflow"
            )


@dataclass(frozen=True, slots=True)
class PreparedVLAJEPATTTRuntime:
    """A raw-model runtime rebound to one dedicated distributed TTT engine."""

    accelerator: Any
    model: nn.Module
    raw_model: nn.Module
    runtime: VLAJEPATTTRuntime
    dataloaders: tuple[Any, ...]
    distributed_type: str


def _require_fresh_accelerator(accelerator: Any) -> None:
    populated = []
    for name in ("_models", "_optimizers", "_schedulers"):
        if tuple(getattr(accelerator, name, ())):
            populated.append(name)
    if populated:
        raise ValueError(
            "MetaTTT requires a fresh dedicated Accelerator; already prepared "
            + ", ".join(populated)
        )


def _configure_deepspeed(
    accelerator: Any,
    runtime: VLAJEPATTTRuntime,
    dataloaders: tuple[Any, ...],
) -> None:
    state = getattr(accelerator, "state", None)
    plugin = getattr(state, "deepspeed_plugin", None)
    config = getattr(plugin, "deepspeed_config", None)
    if not isinstance(config, dict):
        raise ValueError("DeepSpeed Accelerator has no mutable deepspeed_config")

    zero = config.get("zero_optimization", {})
    stage = int(zero.get("stage", 0)) if isinstance(zero, dict) else 0
    if stage > 2:
        raise ValueError(
            "MetaTTT snapshot/rollback currently supports DeepSpeed ZeRO stages 0-2 only"
        )
    if "optimizer" in config:
        raise ValueError(
            "DeepSpeed must use the code-defined independent TTT optimizer"
        )
    if "scheduler" in config:
        raise ValueError("DeepSpeed TTT engine must not define an offline scheduler")
    if config.get("train_micro_batch_size_per_gpu") == "auto" and not dataloaders:
        raise ValueError(
            "DeepSpeed with automatic micro-batch size requires a phase dataloader"
        )
    config["gradient_clipping"] = runtime.optimizer_config.max_grad_norm


def prepare_vla_jepa_ttt_runtime(
    accelerator: Any,
    model: nn.Module,
    runtime: VLAJEPATTTRuntime,
    *dataloaders: Any,
) -> PreparedVLAJEPATTTRuntime:
    """Prepare one model and its *only* optimizer for deployment-time TTT.

    The LoRA runtime must already have been built on ``model``.  This function
    intentionally accepts no offline optimizer or scheduler.  A fresh
    Accelerator prevents DeepSpeed from silently binding the wrong optimizer
    and keeps TTT steps out of the offline learning-rate schedule.
    """

    if runtime.adapters.model is not model:
        raise ValueError("build the MetaTTT runtime on this raw model before prepare")
    if runtime.state.has_pending_snapshot():
        raise RuntimeError("finish the pending TTT transaction before prepare")
    runtime.adapters.assert_only_adapters_trainable()
    _require_fresh_accelerator(accelerator)

    accumulation = int(getattr(accelerator, "gradient_accumulation_steps", 1))
    if accumulation != 1:
        raise ValueError("MetaTTT requires gradient_accumulation_steps=1")

    distributed_type = _distributed_type_name(accelerator)
    loader_tuple = tuple(dataloaders)
    if distributed_type == "DEEPSPEED":
        _configure_deepspeed(accelerator, runtime, loader_tuple)

    prepared = accelerator.prepare(model, runtime.optimizer, *loader_tuple)
    if not isinstance(prepared, (tuple, list)) or len(prepared) != 2 + len(loader_tuple):
        raise RuntimeError("Accelerator returned an unexpected prepare result")
    prepared_model = prepared[0]
    prepared_optimizer = prepared[1]
    prepared_loaders = tuple(prepared[2:])

    raw_model = _unwrap_known_model(accelerator, prepared_model, model)

    if distributed_type == "DEEPSPEED":
        if getattr(prepared_model, "lr_scheduler", None) is not None:
            raise RuntimeError("DeepSpeed attached a scheduler to the TTT-only engine")
        step_backend: TTTStepBackend = _DeepSpeedTTTStepBackend(prepared_model)
    else:
        step_backend = _AccelerateTTTStepBackend(accelerator, prepared_optimizer)

    prepared_runtime = rebind_vla_jepa_ttt_optimizer(
        runtime,
        prepared_optimizer,
        step_backend=step_backend,
    )
    return PreparedVLAJEPATTTRuntime(
        accelerator=accelerator,
        model=prepared_model,
        raw_model=raw_model,
        runtime=prepared_runtime,
        dataloaders=prepared_loaders,
        distributed_type=distributed_type,
    )
