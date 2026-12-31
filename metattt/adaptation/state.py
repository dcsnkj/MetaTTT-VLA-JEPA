"""Transactional and episode-isolated state for test-time adapters."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from torch import Tensor
from torch.optim import Optimizer

from metattt.adaptation.lora import LoRAAdapterManager


@dataclass
class _StateBundle:
    adapter: dict[str, Tensor]
    optimizer: dict[str, Any]


class AdapterStateManager:
    """Bank LoRA and optimizer fast state without cross-episode leakage.

    Only one episode is materialized in a model instance at a time. Switching
    episodes saves the current committed state and loads the selected bank.
    A pending transaction must be committed or rolled back before switching.
    """

    def __init__(self, adapters: LoRAAdapterManager, optimizer: Optimizer) -> None:
        self.adapters = adapters
        self.optimizer = optimizer
        self._baseline = self._capture()
        self._episodes: dict[str, _StateBundle] = {}
        self._pending: dict[str, _StateBundle] = {}
        self.active_episode_id: str | None = None

    @staticmethod
    def _copy_bundle(bundle: _StateBundle) -> _StateBundle:
        return _StateBundle(
            adapter={name: value.detach().clone() for name, value in bundle.adapter.items()},
            optimizer=copy.deepcopy(bundle.optimizer),
        )

    def _capture(self) -> _StateBundle:
        return _StateBundle(
            adapter=self.adapters.adapter_state_dict(),
            optimizer=copy.deepcopy(self.optimizer.state_dict()),
        )

    def _load(self, bundle: _StateBundle) -> None:
        self.adapters.load_adapter_state_dict(bundle.adapter)
        self.optimizer.load_state_dict(copy.deepcopy(bundle.optimizer))
        self.optimizer.zero_grad(set_to_none=True)
        # DeepSpeedOptimizerWrapper intentionally implements zero_grad as a
        # no-op because its normal backward path also steps the engine.  TTT
        # separates backward from commit/rollback, so clear adapter gradients
        # explicitly as well.
        for parameter in self.adapters.adapter_parameters():
            parameter.grad = None

    def activate_episode(self, episode_id: str) -> None:
        if not episode_id:
            raise ValueError("episode_id must be non-empty")
        if episode_id == self.active_episode_id:
            return
        if self.active_episode_id is not None:
            if self.active_episode_id in self._pending:
                raise RuntimeError("commit or rollback before switching episodes")
            self._episodes[self.active_episode_id] = self._capture()

        bundle = self._episodes.get(episode_id, self._baseline)
        self._load(bundle)
        self.active_episode_id = episode_id

    def snapshot(self) -> None:
        episode_id = self._require_active()
        if episode_id in self._pending:
            raise RuntimeError("the active episode already has a pending snapshot")
        self._pending[episode_id] = self._capture()

    def pending_adapter_state(self) -> dict[str, Tensor]:
        episode_id = self._require_active()
        if episode_id not in self._pending:
            raise RuntimeError("snapshot must be called before requesting the reference state")
        return {
            name: value.detach().clone()
            for name, value in self._pending[episode_id].adapter.items()
        }

    def commit(self) -> None:
        episode_id = self._require_active()
        if episode_id not in self._pending:
            raise RuntimeError("there is no pending snapshot to commit")
        self._episodes[episode_id] = self._capture()
        del self._pending[episode_id]

    def rollback(self) -> None:
        episode_id = self._require_active()
        if episode_id not in self._pending:
            raise RuntimeError("there is no pending snapshot to roll back")
        snapshot = self._pending.pop(episode_id)
        self._load(snapshot)
        self._episodes[episode_id] = self._copy_bundle(snapshot)

    def reset_episode(self, episode_id: str | None = None) -> None:
        target = episode_id or self._require_active()
        self._episodes.pop(target, None)
        self._pending.pop(target, None)
        if target == self.active_episode_id:
            self._load(self._baseline)
            self.active_episode_id = None

    def detach_state(self) -> None:
        """Detach gradients and optimizer tensors at a window boundary."""

        for parameter in self.adapters.adapter_parameters():
            if parameter.grad is not None:
                parameter.grad = parameter.grad.detach()
        for state in self.optimizer.state.values():
            for key, value in tuple(state.items()):
                if isinstance(value, Tensor):
                    state[key] = value.detach()

    def has_pending_snapshot(self) -> bool:
        return (
            self.active_episode_id is not None
            and self.active_episode_id in self._pending
        )

    def _require_active(self) -> str:
        if self.active_episode_id is None:
            raise RuntimeError("activate an episode before managing adapter state")
        return self.active_episode_id
