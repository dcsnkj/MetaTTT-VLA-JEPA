"""Small, simulator-independent helpers for VLA policy rollouts in LIBERO.

The upstream LIBERO evaluator mixes model transport, action scaling and task
success accounting in one script.  These helpers keep the parts that affect
scientific validity explicit and unit-testable.  In particular, the canonical
success signal is the task predicate; ``done`` is retained only as evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class LiberoPolicyAction:
    """One model action represented at each boundary of the rollout API."""

    normalized: np.ndarray
    unnormalized: np.ndarray
    simulator: np.ndarray
    chunk_offset: int
    inference_step: bool


@dataclass(frozen=True)
class LiberoStepSignals:
    """Success-related signals without conflating episode termination and success."""

    reward: float
    done: bool
    task_predicate: bool

    @property
    def success(self) -> bool:
        """Return the canonical LIBERO success decision."""

        return self.task_predicate


ContactPerturbationMode = Literal[
    "none",
    "hold_closed_after_contact",
    "hold_open_after_contact",
    "hold_open_after_contact_and_stable_grasp",
]


@dataclass(frozen=True)
class LiberoContactPerturbationApplication:
    """One executed action plus auditable intervention metadata."""

    action: np.ndarray
    applied: bool
    source_contact_policy_step: int | None
    application_index: int | None


class LiberoContactActionPerturbation:
    """Apply a bounded action intervention only after observed target contact.

    Both enabled modes suppress the six continuous action channels for a fixed
    number of subsequent simulator steps.  ``hold_closed_after_contact`` sends
    the LIBERO closed-gripper command (+1), while both open modes send the
    open-gripper command (-1).  The stable-grasp variant waits until contact and
    stable grasp are simultaneously observed, so the intervention tests object
    retention instead of merely delaying the first grasp attempt.  The
    intervention changes physical execution, never oracle observations or
    phase labels, and activates at most once per episode.
    """

    def __init__(
        self,
        *,
        mode: ContactPerturbationMode = "none",
        steps: int = 0,
        gripper_index: int = 6,
    ) -> None:
        if mode not in {
            "none",
            "hold_closed_after_contact",
            "hold_open_after_contact",
            "hold_open_after_contact_and_stable_grasp",
        }:
            raise ValueError(f"unsupported contact perturbation mode: {mode}")
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
            raise ValueError("contact perturbation steps must be a non-negative integer")
        if mode == "none" and steps != 0:
            raise ValueError("contact perturbation steps must be zero when mode is none")
        if mode != "none" and steps <= 0:
            raise ValueError("enabled contact perturbation requires positive steps")
        if not isinstance(gripper_index, int) or isinstance(gripper_index, bool):
            raise ValueError("gripper_index must be an integer")
        self.mode = mode
        self.steps = steps
        self.gripper_index = gripper_index
        self._source_contact_policy_step: int | None = None
        self._remaining_steps = 0
        self._applied_policy_steps: list[int] = []

    @property
    def source_contact_policy_step(self) -> int | None:
        return self._source_contact_policy_step

    @property
    def applied_policy_steps(self) -> tuple[int, ...]:
        return tuple(self._applied_policy_steps)

    def observe(
        self,
        policy_step: int,
        *,
        target_contact: bool | None,
        stable_grasp: bool | None = None,
    ) -> None:
        """Arm once after a real simulator target-contact observation."""

        if not isinstance(policy_step, int) or isinstance(policy_step, bool) or policy_step < 0:
            raise ValueError("policy_step must be a non-negative integer")
        if target_contact not in {True, False, None}:
            raise ValueError("target_contact must be bool or None")
        if stable_grasp not in {True, False, None}:
            raise ValueError("stable_grasp must be bool or None")
        observed_arming_event = target_contact is True
        if self.mode == "hold_open_after_contact_and_stable_grasp":
            observed_arming_event = observed_arming_event and stable_grasp is True
        if (
            self.mode != "none"
            and observed_arming_event
            and self._source_contact_policy_step is None
        ):
            self._source_contact_policy_step = policy_step
            self._remaining_steps = self.steps

    def apply(
        self,
        policy_step: int,
        simulator_action: Any,
    ) -> LiberoContactPerturbationApplication:
        """Return the action that must actually be sent to LIBERO."""

        if not isinstance(policy_step, int) or isinstance(policy_step, bool) or policy_step < 0:
            raise ValueError("policy_step must be a non-negative integer")
        action = _one_dimensional(
            simulator_action,
            name="simulator_action",
            size=7,
        ).copy()
        if self._remaining_steps <= 0:
            return LiberoContactPerturbationApplication(
                action=action,
                applied=False,
                source_contact_policy_step=self._source_contact_policy_step,
                application_index=None,
            )
        if not 0 <= self.gripper_index < action.size:
            raise ValueError("gripper_index is outside the action dimension")

        action[:] = 0.0
        action[self.gripper_index] = (
            -1.0
            if self.mode
            in {
                "hold_open_after_contact",
                "hold_open_after_contact_and_stable_grasp",
            }
            else 1.0
        )
        application_index = len(self._applied_policy_steps)
        self._applied_policy_steps.append(policy_step)
        self._remaining_steps -= 1
        return LiberoContactPerturbationApplication(
            action=action,
            applied=True,
            source_contact_policy_step=self._source_contact_policy_step,
            application_index=application_index,
        )

    def as_report_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "configured_steps": self.steps,
            "source_contact_policy_step": self._source_contact_policy_step,
            "applied_policy_steps": list(self._applied_policy_steps),
        }


def _one_dimensional(value: Any, *, name: str, size: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.size != size:
        raise ValueError(f"{name} must contain {size} values, got shape {np.shape(value)}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return array


def quaternion_to_axis_angle(quaternion: Any) -> np.ndarray:
    """Convert LIBERO's ``[x, y, z, w]`` quaternion to an axis-angle vector."""

    quat = _one_dimensional(quaternion, name="quaternion", size=4).astype(
        np.float64, copy=True
    )
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(max(0.0, 1.0 - quat[3] * quat[3]))
    if denominator <= 1e-8:
        return np.zeros(3, dtype=np.float32)
    value = quat[:3] * (2.0 * np.arccos(quat[3]) / denominator)
    return value.astype(np.float32)


def libero_policy_state(observation: Mapping[str, Any]) -> np.ndarray:
    """Build the raw eight-dimensional state used by VLA-JEPA's LIBERO model."""

    required = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
    missing = [key for key in required if key not in observation]
    if missing:
        raise KeyError(f"LIBERO observation is missing state keys: {missing}")
    return np.concatenate(
        (
            _one_dimensional(
                observation["robot0_eef_pos"], name="robot0_eef_pos", size=3
            ),
            quaternion_to_axis_angle(observation["robot0_eef_quat"]),
            _one_dimensional(
                observation["robot0_gripper_qpos"],
                name="robot0_gripper_qpos",
                size=2,
            ),
        )
    ).astype(np.float32, copy=False)


def rotate_libero_image(image: Any) -> np.ndarray:
    """Apply the upstream evaluator's 180-degree camera rotation."""

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"LIBERO RGB image must be HxWx3, got {array.shape}")
    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating):
            scale = 255.0 if float(array.max(initial=0.0)) <= 1.0 else 1.0
            array = np.clip(array * scale, 0, 255).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array[::-1, ::-1])


def unnormalize_libero_action_chunk(
    normalized_actions: Any,
    action_statistics: Mapping[str, Sequence[float]],
    *,
    lower_key: str = "min",
    upper_key: str = "max",
    gripper_index: int = 6,
    gripper_threshold: float = 0.5,
) -> np.ndarray:
    """Undo the exact min/max transform used by ``Libero4in1DataConfig``.

    The released VLA-JEPA LIBERO training configuration uses ``min_max`` for
    the six continuous channels and a binary, unscaled gripper channel.  The
    bound names are parameters so a future q01/q99 ablation must be explicit.
    """

    normalized = np.asarray(normalized_actions, dtype=np.float32)
    if normalized.ndim != 2:
        raise ValueError(
            "normalized_actions must have shape [chunk, action_dim], "
            f"got {normalized.shape}"
        )
    if not np.isfinite(normalized).all():
        raise ValueError("normalized_actions contains NaN or Inf")
    action_dim = normalized.shape[1]
    if not 0 <= gripper_index < action_dim:
        raise ValueError("gripper_index is outside the action dimension")
    try:
        lower = _one_dimensional(
            action_statistics[lower_key], name=lower_key, size=action_dim
        )
        upper = _one_dimensional(
            action_statistics[upper_key], name=upper_key, size=action_dim
        )
    except KeyError as exc:
        raise KeyError(
            f"action statistics require {lower_key!r} and {upper_key!r}"
        ) from exc
    if np.any(upper < lower):
        raise ValueError("action statistics contain an upper bound below a lower bound")
    mask = np.asarray(
        action_statistics.get("mask", np.ones(action_dim, dtype=bool)), dtype=bool
    ).reshape(-1)
    if mask.size != action_dim:
        raise ValueError(f"action mask must contain {action_dim} values")

    clipped = np.clip(normalized, -1.0, 1.0).copy()
    clipped[:, gripper_index] = (
        clipped[:, gripper_index] >= gripper_threshold
    ).astype(np.float32)
    return np.where(
        mask[None, :],
        0.5 * (clipped + 1.0) * (upper - lower)[None, :] + lower[None, :],
        clipped,
    ).astype(np.float32, copy=False)


def to_libero_simulator_action(
    unnormalized_action: Any,
    *,
    gripper_index: int = 6,
    open_threshold: float = 0.5,
) -> np.ndarray:
    """Map the model's binary open value to LIBERO's ``-1=open,+1=close``."""

    action = np.asarray(unnormalized_action, dtype=np.float32).reshape(-1)
    if action.size != 7:
        raise ValueError(f"LIBERO action must contain 7 values, got {action.size}")
    if not np.isfinite(action).all():
        raise ValueError("LIBERO action contains NaN or Inf")
    result = action.copy()
    result[gripper_index] = 1.0 - 2.0 * float(
        result[gripper_index] >= open_threshold
    )
    return result


class LiberoActionChunkBuffer:
    """Consume one normalized VLA-JEPA action chunk without stale reuse."""

    def __init__(
        self,
        *,
        chunk_size: int,
        action_statistics: Mapping[str, Sequence[float]],
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = int(chunk_size)
        self.action_statistics = action_statistics
        self._next_step = 0
        self._normalized: np.ndarray | None = None
        self._unnormalized: np.ndarray | None = None

    @property
    def next_step(self) -> int:
        return self._next_step

    @property
    def needs_inference(self) -> bool:
        return self._next_step % self.chunk_size == 0

    def reset(self) -> None:
        self._next_step = 0
        self._normalized = None
        self._unnormalized = None

    def discard_pending_chunk(self) -> None:
        """Force fresh inference after a committed mid-chunk policy update.

        The stream advances to the next chunk boundary rather than returning
        to zero, distinguishing stale-action invalidation from episode reset.
        """

        remainder = self._next_step % self.chunk_size
        if remainder:
            self._next_step += self.chunk_size - remainder
        self._normalized = None
        self._unnormalized = None

    def consume(self, normalized_chunk: Any | None = None) -> LiberoPolicyAction:
        """Consume the next action, accepting a new chunk only at its boundary."""

        offset = self._next_step % self.chunk_size
        inference_step = offset == 0
        if inference_step:
            if normalized_chunk is None:
                if self._normalized is None and self._next_step > 0:
                    raise RuntimeError(
                        "action chunk buffer has not been initialized after invalidation"
                    )
                raise ValueError("a fresh normalized chunk is required at this step")
            normalized = np.asarray(normalized_chunk, dtype=np.float32)
            if normalized.shape != (self.chunk_size, 7):
                raise ValueError(
                    "normalized chunk must have shape "
                    f"({self.chunk_size}, 7), got {normalized.shape}"
                )
            self._normalized = normalized.copy()
            self._unnormalized = unnormalize_libero_action_chunk(
                self._normalized, self.action_statistics
            )
        elif normalized_chunk is not None:
            raise ValueError("a new action chunk is only allowed at a chunk boundary")
        if self._normalized is None or self._unnormalized is None:
            raise RuntimeError("action chunk buffer has not been initialized")

        record = LiberoPolicyAction(
            normalized=self._normalized[offset].copy(),
            unnormalized=self._unnormalized[offset].copy(),
            simulator=to_libero_simulator_action(self._unnormalized[offset]),
            chunk_offset=offset,
            inference_step=inference_step,
        )
        self._next_step += 1
        return record


def _success_callable(environment: Any) -> Any:
    for candidate in (environment, getattr(environment, "env", None)):
        method = getattr(candidate, "_check_success", None)
        if callable(method):
            return method
    raise AttributeError("LIBERO environment exposes no callable _check_success()")


def libero_step_signals(environment: Any, *, reward: Any, done: Any) -> LiberoStepSignals:
    """Read reward/termination and independently query the real task predicate."""

    reward_value = float(reward)
    if not np.isfinite(reward_value):
        raise ValueError("reward is NaN or Inf")
    return LiberoStepSignals(
        reward=reward_value,
        done=bool(done),
        task_predicate=bool(_success_callable(environment)()),
    )
