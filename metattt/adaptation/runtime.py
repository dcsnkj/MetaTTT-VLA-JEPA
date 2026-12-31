"""Configuration-to-runtime bridge for VLA-JEPA test-time adaptation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from torch import nn
from torch.optim import Optimizer

from metattt.adaptation.engine import PhaseTTTAdapter
from metattt.adaptation.lora import (
    DEFAULT_FORBIDDEN_MODULE_PATTERNS,
    LoRAAdapterManager,
    inject_lora_adapters,
)
from metattt.adaptation.optimizer import TTTOptimizerConfig, build_ttt_optimizer
from metattt.adaptation.optimizer import TTTStepBackend
from metattt.adaptation.phase_split import PhaseSplitConfig
from metattt.adaptation.state import AdapterStateManager
from metattt.adaptation.validator import ValidationConfig


_MISSING = object()


def _get(config: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(config, Mapping) and name in config:
        return config[name]
    if hasattr(config, name):
        return getattr(config, name)
    if default is _MISSING:
        raise ValueError(f"MetaTTT config is missing required field {name!r}")
    return default


def _patterns(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of regular expressions")
    try:
        patterns = tuple(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a sequence of regular expressions") from error
    if not patterns or not all(isinstance(pattern, str) and pattern for pattern in patterns):
        raise ValueError(f"{name} must contain non-empty strings")
    return patterns


@dataclass(frozen=True, slots=True)
class VLAJEPATTTRuntime:
    """Objects that must remain separate from the offline training optimizer."""

    adapters: LoRAAdapterManager
    optimizer: Optimizer
    state: AdapterStateManager
    engine: PhaseTTTAdapter
    optimizer_config: TTTOptimizerConfig
    validation_config: ValidationConfig
    phase_split_config: PhaseSplitConfig


def rebind_vla_jepa_ttt_optimizer(
    runtime: VLAJEPATTTRuntime,
    optimizer: Optimizer,
    *,
    step_backend: TTTStepBackend | None = None,
) -> VLAJEPATTTRuntime:
    """Rebuild transactional state after a launcher wraps the TTT optimizer.

    Optimizer wrappers are created after the raw model and its LoRA modules are
    prepared.  Snapshot state must therefore reference the wrapped optimizer,
    while the adapter whitelist continues to reference the unwrapped model.
    """

    if optimizer is runtime.optimizer and step_backend is None:
        return runtime
    state = AdapterStateManager(runtime.adapters, optimizer)
    engine = PhaseTTTAdapter(
        runtime.adapters,
        optimizer,
        state,
        runtime.optimizer_config,
        step_backend=step_backend,
    )
    return VLAJEPATTTRuntime(
        adapters=runtime.adapters,
        optimizer=optimizer,
        state=state,
        engine=engine,
        optimizer_config=runtime.optimizer_config,
        validation_config=runtime.validation_config,
        phase_split_config=runtime.phase_split_config,
    )


def build_vla_jepa_ttt_runtime(model: nn.Module, config: Any) -> VLAJEPATTTRuntime:
    """Inject shared-policy LoRA and construct an independent TTT runtime.

    Call this on the raw VLA-JEPA framework before Accelerate, DDP or DeepSpeed
    wraps it. ``include_patterns`` are matched against the raw model's full
    ``named_modules()`` paths. User exclusions can only extend, never replace,
    the built-in target/predictor/action deny list.
    """

    model_module = type(model).__module__
    if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)) or (
        model_module.startswith("deepspeed") and hasattr(model, "module")
    ):
        raise ValueError("inject MetaTTT LoRA before distributed model wrapping")

    metattt_config = _get(config, "metattt")
    adaptation_config = _get(metattt_config, "adaptation")
    include_patterns = _patterns(
        _get(adaptation_config, "include_patterns"), "include_patterns"
    )
    extra_exclusions = _get(adaptation_config, "exclude_patterns", ())
    if extra_exclusions:
        extra_exclusions = _patterns(extra_exclusions, "exclude_patterns")
    else:
        extra_exclusions = ()

    adapters = inject_lora_adapters(
        model,
        include_patterns=include_patterns,
        exclude_patterns=DEFAULT_FORBIDDEN_MODULE_PATTERNS + tuple(extra_exclusions),
        rank=int(_get(adaptation_config, "rank", 4)),
        alpha=float(_get(adaptation_config, "alpha", 8.0)),
        dropout=float(_get(adaptation_config, "dropout", 0.0)),
    )
    optimizer_config = TTTOptimizerConfig(
        learning_rate=float(_get(adaptation_config, "learning_rate", 1e-5)),
        max_steps=int(_get(adaptation_config, "max_steps", 3)),
        max_grad_norm=float(_get(adaptation_config, "max_grad_norm", 1.0)),
        weight_decay=float(_get(adaptation_config, "weight_decay", 0.0)),
        drift_weight=float(_get(adaptation_config, "drift_weight", 1e-3)),
    )
    optimizer = build_ttt_optimizer(adapters, optimizer_config)
    state = AdapterStateManager(adapters, optimizer)
    engine = PhaseTTTAdapter(adapters, optimizer, state, optimizer_config)

    validation_node = _get(metattt_config, "validation", {})
    score_threshold = _get(validation_node, "score_threshold", None)
    validation_config = ValidationConfig(
        min_phase_improvement=float(
            _get(validation_node, "min_phase_improvement", 0.0)
        ),
        max_nonphase_degradation=float(
            _get(validation_node, "max_nonphase_degradation", 0.02)
        ),
        max_action_drift=float(_get(validation_node, "max_action_drift", 0.10)),
        score_threshold=(
            None if score_threshold is None else float(score_threshold)
        ),
        nonphase_penalty=float(_get(validation_node, "nonphase_penalty", 1.0)),
        action_penalty=float(_get(validation_node, "action_penalty", 1.0)),
    )
    phase_split_config = PhaseSplitConfig(
        validation_fraction=float(
            _get(validation_node, "held_out_fraction", 0.25)
        ),
        strategy=_get(validation_node, "phase_split_strategy", "uniform"),
        min_train_positions=int(
            _get(validation_node, "min_train_positions", 1)
        ),
        min_validation_positions=int(
            _get(validation_node, "min_validation_positions", 1)
        ),
    )
    return VLAJEPATTTRuntime(
        adapters=adapters,
        optimizer=optimizer,
        state=state,
        engine=engine,
        optimizer_config=optimizer_config,
        validation_config=validation_config,
        phase_split_config=phase_split_config,
    )
