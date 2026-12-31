"""Minimal, auditable LoRA injection for test-time adaptation."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence

import torch
from torch import Tensor, nn


DEFAULT_FORBIDDEN_MODULE_PATTERNS = (
    r"(^|\.)(vj_encoder|target_encoder)(\.|$)",
    r"(^|\.)(vj_predictor|world_predictor|predictor)(\.|$)",
    r"(^|\.)(action_model|action_head|action_expert)(\.|$)",
)


class LoRALinear(nn.Module):
    """Frozen ``nn.Linear`` plus a trainable low-rank residual."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear only supports torch.nn.Linear")
        if not isinstance(rank, int) or rank <= 0:
            raise ValueError("rank must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.base_layer = base_layer
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(dropout)
        self.lora_down = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, base_layer.out_features, bias=False)
        self.lora_down.to(device=base_layer.weight.device, dtype=base_layer.weight.dtype)
        self.lora_up.to(device=base_layer.weight.device, dtype=base_layer.weight.dtype)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

        for parameter in self.base_layer.parameters():
            parameter.requires_grad_(False)
        self.lora_down.weight.requires_grad_(True)
        self.lora_up.weight.requires_grad_(True)

    def forward(self, inputs: Tensor) -> Tensor:
        residual = self.lora_up(self.lora_down(self.dropout(inputs)))
        return self.base_layer(inputs) + residual * self.scaling


class LoRAAdapterManager:
    """Own the exact LoRA parameter whitelist used by the TTT optimizer."""

    def __init__(self, model: nn.Module, module_names: Sequence[str]) -> None:
        if not module_names:
            raise ValueError("at least one LoRA module is required")
        self.model = model
        self.module_names = tuple(module_names)
        self.assert_only_adapters_trainable()

    def named_adapter_parameters(self) -> Iterator[tuple[str, nn.Parameter]]:
        for module_name in self.module_names:
            module = self.model.get_submodule(module_name)
            if not isinstance(module, LoRALinear):
                raise RuntimeError(f"registered LoRA module was replaced: {module_name}")
            yield f"{module_name}.lora_down.weight", module.lora_down.weight
            yield f"{module_name}.lora_up.weight", module.lora_up.weight

    def adapter_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(parameter for _, parameter in self.named_adapter_parameters())

    def trainable_parameter_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.named_adapter_parameters())

    def assert_only_adapters_trainable(self) -> None:
        expected = {name for name, _ in self.named_adapter_parameters()}
        actual = {name for name, parameter in self.model.named_parameters() if parameter.requires_grad}
        if actual != expected:
            unexpected = sorted(actual - expected)
            missing = sorted(expected - actual)
            raise RuntimeError(
                "TTT trainable parameter set does not match the LoRA whitelist; "
                f"unexpected={unexpected}, missing={missing}"
            )

    def adapter_state_dict(self) -> dict[str, Tensor]:
        return {
            name: parameter.detach().clone()
            for name, parameter in self.named_adapter_parameters()
        }

    def load_adapter_state_dict(self, state: Mapping[str, Tensor]) -> None:
        parameters = dict(self.named_adapter_parameters())
        if set(state) != set(parameters):
            raise ValueError(
                "adapter state keys do not match; "
                f"expected={sorted(parameters)}, got={sorted(state)}"
            )
        with torch.no_grad():
            for name, parameter in parameters.items():
                source = state[name]
                if source.shape != parameter.shape:
                    raise ValueError(
                        f"adapter state shape mismatch for {name}: "
                        f"expected {tuple(parameter.shape)}, got {tuple(source.shape)}"
                    )
                parameter.copy_(source.to(device=parameter.device, dtype=parameter.dtype))

    def normalized_drift_l2(self, reference: Mapping[str, Tensor]) -> Tensor:
        parameters = dict(self.named_adapter_parameters())
        if set(reference) != set(parameters):
            raise ValueError("reference adapter state keys do not match the whitelist")
        total: Tensor | None = None
        count = 0
        for name, parameter in parameters.items():
            source = reference[name].to(device=parameter.device, dtype=parameter.dtype)
            value = (parameter - source).square().sum()
            total = value if total is None else total + value
            count += parameter.numel()
        if total is None or count == 0:
            raise RuntimeError("LoRA whitelist has no parameters")
        return total / count


def _matches_any(name: str, patterns: Iterable[re.Pattern[str]]) -> bool:
    return any(pattern.search(name) is not None for pattern in patterns)


def inject_lora_adapters(
    model: nn.Module,
    *,
    include_patterns: Sequence[str],
    exclude_patterns: Sequence[str] = DEFAULT_FORBIDDEN_MODULE_PATTERNS,
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.0,
) -> LoRAAdapterManager:
    """Freeze ``model`` and inject LoRA only into explicitly included linears.

    Patterns are regular expressions matched against full module names.  The
    deny list is applied after the allow list so target encoders, predictors and
    action heads cannot be enabled accidentally by a broad expression.
    """

    if not include_patterns:
        raise ValueError("include_patterns must explicitly name shared policy modules")
    includes = tuple(re.compile(pattern) for pattern in include_patterns)
    excludes = tuple(re.compile(pattern) for pattern in exclude_patterns)

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    candidates: list[str] = []
    forbidden_matches: list[str] = []
    for name, module in list(model.named_modules()):
        if not name or not isinstance(module, nn.Linear):
            continue
        if not _matches_any(name, includes):
            continue
        if _matches_any(name, excludes):
            forbidden_matches.append(name)
            continue
        candidates.append(name)

    if forbidden_matches:
        raise ValueError(
            "include_patterns matched forbidden TTT modules: "
            + ", ".join(sorted(forbidden_matches))
        )
    if not candidates:
        raise ValueError("include_patterns did not match any allowed nn.Linear modules")

    for name in candidates:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        base_layer = getattr(parent, child_name)
        if not isinstance(base_layer, nn.Linear):
            raise RuntimeError(f"module changed during LoRA injection: {name}")
        adapter = LoRALinear(
            base_layer,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
        adapter.train(base_layer.training)
        setattr(parent, child_name, adapter)

    return LoRAAdapterManager(model, candidates)
