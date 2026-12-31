"""Privileged simulator-state diagnosis for the first MetaTTT oracle study.

This module intentionally uses only compact state/event signals.  It is the
causal oracle used before a VLM phase classifier is introduced, and it never
falls back to full-video adaptation when its confidence is low.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import torch
from torch import Tensor

from metattt.schemas import FailureContext


PHASE_NAMES = (
    "approach",
    "pre_contact",
    "contact",
    "engage",
    "manipulate",
    "release",
    "post_condition",
)
_PHASE_TO_INDEX = {name: index for index, name in enumerate(PHASE_NAMES)}


def _optional_finite(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite when provided")
    return result


def _string_tuple(values: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of strings")
    result = tuple(values)
    if any(not isinstance(value, str) or not value.strip() for value in result):
        raise ValueError(f"{name} must contain non-empty strings")
    return result


def _action_tuple(action: Sequence[float] | Tensor | None) -> tuple[float, ...] | None:
    if action is None:
        return None
    tensor = torch.as_tensor(action, dtype=torch.float32).detach().cpu().flatten()
    if tensor.numel() == 0 or not torch.isfinite(tensor).all():
        raise ValueError("action must contain finite values")
    return tuple(float(value) for value in tensor)


@dataclass(frozen=True, slots=True)
class OracleObservation:
    """One simulator step reduced to phase-relevant privileged signals.

    Optional values remain optional rather than being guessed by adapters.  The
    monitor accounts for missing signals in its confidence and abstains if the
    phase is not sufficiently supported.
    """

    episode_id: str
    step_index: int
    eef_object_distance: float | None = None
    object_speed: float | None = None
    target_contact: bool | None = None
    gripper_closed: bool | None = None
    stable_grasp: bool | None = None
    task_success: bool | None = None
    task_progress: float | None = None
    terminal: bool = False
    failure_observed: bool = False
    phase_hint: str | None = None
    failure_type_hint: str | None = None
    predicate_violations: tuple[str, ...] = ()
    object_labels: tuple[str, ...] = ()
    action_semantics: tuple[str, ...] = ()
    action: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.episode_id:
            raise ValueError("episode_id must be non-empty")
        if not isinstance(self.step_index, int) or isinstance(self.step_index, bool):
            raise ValueError("step_index must be an integer")
        if self.step_index < 0:
            raise ValueError("step_index must be non-negative")
        for name in ("eef_object_distance", "object_speed", "task_progress"):
            object.__setattr__(self, name, _optional_finite(getattr(self, name), name))
        if self.eef_object_distance is not None and self.eef_object_distance < 0:
            raise ValueError("eef_object_distance must be non-negative")
        if self.object_speed is not None and self.object_speed < 0:
            raise ValueError("object_speed must be non-negative")
        if self.task_progress is not None and not 0 <= self.task_progress <= 1:
            raise ValueError("task_progress must be in [0, 1]")
        for name in ("target_contact", "gripper_closed", "stable_grasp", "task_success"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be bool or None")
        if self.phase_hint is not None and self.phase_hint not in PHASE_NAMES:
            raise ValueError(f"unknown phase_hint: {self.phase_hint}")
        if self.failure_type_hint is not None and not self.failure_type_hint.strip():
            raise ValueError("failure_type_hint must be non-empty when provided")
        for name in ("predicate_violations", "object_labels", "action_semantics"):
            object.__setattr__(self, name, _string_tuple(getattr(self, name), name))
        object.__setattr__(self, "action", _action_tuple(self.action))

    def feature_vector(self) -> Tensor:
        """Return a finite state vector with explicit availability indicators."""

        def scalar(value: float | bool | None) -> tuple[float, float]:
            if value is None:
                return 0.0, 0.0
            return float(value), 1.0

        values: list[float] = []
        for value in (
            self.eef_object_distance,
            self.object_speed,
            self.target_contact,
            self.gripper_closed,
            self.stable_grasp,
            self.task_success,
            self.task_progress,
        ):
            encoded, available = scalar(value)
            values.extend((encoded, available))
        values.extend((float(self.terminal), float(self.failure_observed)))
        return torch.tensor(values, dtype=torch.float32)


ContactEndReason = Literal[
    "stable_grasp",
    "object_motion",
    "contact_lost",
    "episode_end",
]


@dataclass(frozen=True, slots=True)
class ContactEvent:
    """A half-open contact-phase interval ``[start_step, end_step)``."""

    start_step: int
    end_step: int | None
    end_reason: ContactEndReason | None

    def __post_init__(self) -> None:
        if self.start_step < 0:
            raise ValueError("start_step must be non-negative")
        if self.end_step is None:
            if self.end_reason is not None:
                raise ValueError("an open contact event cannot have an end_reason")
        else:
            if self.end_step <= self.start_step:
                raise ValueError("contact interval must contain at least one step")
            if self.end_reason is None:
                raise ValueError("a closed contact event requires an end_reason")


@dataclass(frozen=True, slots=True)
class OracleDiagnosis:
    """Phase/risk decision that safely gates retrieval and parameter updates."""

    episode_id: str
    instruction: str
    phase_name: str
    phase_distribution: Tensor
    confidence: float
    failure_type: str
    risk_score: float
    should_adapt: bool
    retrieval_phases: tuple[str, ...]
    evidence: tuple[str, ...]
    noop_reason: str | None
    recent_observations: Tensor = field(repr=False)
    recent_actions: Tensor | None = field(default=None, repr=False)
    object_labels: tuple[str, ...] = ()
    action_semantics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.phase_name not in PHASE_NAMES:
            raise ValueError(f"unknown phase_name: {self.phase_name}")
        if self.phase_distribution.shape != (len(PHASE_NAMES),):
            raise ValueError("phase_distribution shape does not match PHASE_NAMES")
        if not torch.isfinite(self.phase_distribution).all():
            raise ValueError("phase_distribution must be finite")
        total = float(self.phase_distribution.sum())
        if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("phase_distribution must sum to one")
        if not 0 <= self.confidence <= 1 or not math.isfinite(self.confidence):
            raise ValueError("confidence must be finite and in [0, 1]")
        if not 0 <= self.risk_score <= 1 or not math.isfinite(self.risk_score):
            raise ValueError("risk_score must be finite and in [0, 1]")
        if self.should_adapt:
            if self.noop_reason is not None:
                raise ValueError("an adaptation decision cannot have a noop_reason")
            if self.retrieval_phases != (self.phase_name,):
                raise ValueError("oracle adaptation must retrieve only the diagnosed phase")
        else:
            if self.retrieval_phases:
                raise ValueError("a no-op diagnosis cannot expose retrieval phases")
            if self.noop_reason is None:
                raise ValueError("a no-op diagnosis requires a reason")

    @property
    def phase_index(self) -> int:
        return _PHASE_TO_INDEX[self.phase_name]

    @property
    def phase_names(self) -> tuple[str, ...]:
        """Labels corresponding to ``phase_distribution`` positions."""

        return PHASE_NAMES

    def to_failure_context(self, *, require_adaptation: bool = True) -> FailureContext:
        """Construct the existing retrieval contract without weakening no-op gates."""

        if require_adaptation and not self.should_adapt:
            raise RuntimeError(f"diagnosis is a no-op: {self.noop_reason}")
        return FailureContext(
            episode_id=self.episode_id,
            instruction=self.instruction,
            recent_observations=self.recent_observations,
            recent_actions=self.recent_actions,
            object_labels=self.object_labels,
            action_semantics=self.action_semantics,
            phase_distribution=self.phase_distribution,
            failure_type=self.failure_type,
            risk_score=self.risk_score,
        )


@dataclass(frozen=True, slots=True)
class OraclePhaseConfig:
    history_size: int = 12
    pre_contact_distance: float = 0.08
    object_motion_speed: float = 0.015
    min_distance_progress: float = 0.01
    min_task_progress: float = 0.02
    risk_threshold: float = 0.65
    confidence_threshold: float = 0.60
    phase_timeouts: Mapping[str, int] = field(
        default_factory=lambda: {
            "approach": 12,
            "pre_contact": 8,
            "contact": 5,
            "engage": 8,
            "manipulate": 12,
            "release": 8,
        }
    )

    def __post_init__(self) -> None:
        if not isinstance(self.history_size, int) or self.history_size < 2:
            raise ValueError("history_size must be an integer >= 2")
        for name in (
            "pre_contact_distance",
            "object_motion_speed",
            "min_distance_progress",
            "min_task_progress",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("risk_threshold", "confidence_threshold"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        unknown = set(self.phase_timeouts) - set(PHASE_NAMES)
        if unknown:
            raise ValueError(f"unknown timeout phases: {sorted(unknown)}")
        if any(not isinstance(value, int) or value <= 0 for value in self.phase_timeouts.values()):
            raise ValueError("phase timeouts must be positive integers")


class OraclePhaseMonitor:
    """State machine for privileged LIBERO/RoboCasa failure diagnosis."""

    def __init__(
        self,
        *,
        episode_id: str,
        instruction: str,
        config: OraclePhaseConfig | None = None,
    ) -> None:
        if not episode_id:
            raise ValueError("episode_id must be non-empty")
        if not instruction:
            raise ValueError("instruction must be non-empty")
        self.config = config or OraclePhaseConfig()
        self.episode_id = episode_id
        self.instruction = instruction
        self._history: deque[OracleObservation] = deque(maxlen=self.config.history_size)
        self._phase = "approach"
        self._phase_start_step = 0
        self._contact_start: int | None = None
        self._contact_events: list[ContactEvent] = []
        self._previous_target_contact: bool | None = None

    @property
    def contact_events(self) -> tuple[ContactEvent, ...]:
        events = list(self._contact_events)
        if self._contact_start is not None:
            events.append(ContactEvent(self._contact_start, None, None))
        return tuple(events)

    def reset_episode(self, *, episode_id: str, instruction: str | None = None) -> None:
        if not episode_id:
            raise ValueError("episode_id must be non-empty")
        self.episode_id = episode_id
        if instruction is not None:
            if not instruction:
                raise ValueError("instruction must be non-empty")
            self.instruction = instruction
        self._history.clear()
        self._phase = "approach"
        self._phase_start_step = 0
        self._contact_start = None
        self._contact_events.clear()
        self._previous_target_contact = None

    def update(self, observation: OracleObservation) -> OracleDiagnosis:
        if observation.episode_id != self.episode_id:
            raise ValueError(
                f"observation episode {observation.episode_id!r} does not match "
                f"monitor episode {self.episode_id!r}"
            )
        if self._history and observation.step_index <= self._history[-1].step_index:
            raise ValueError("step_index must increase strictly within an episode")

        previous_phase = self._phase
        contact_started = (
            observation.target_contact is True
            and self._previous_target_contact is not True
            and self._contact_start is None
        )
        contact_end_reason = self._update_contact_event(observation)
        inferred_phase = self._infer_phase(
            observation,
            previous_phase,
            contact_started=contact_started,
        )
        if inferred_phase != self._phase:
            self._phase = inferred_phase
            self._phase_start_step = observation.step_index
        self._history.append(observation)

        failed_phase, failure_type, risk, evidence = self._infer_failure(
            observation,
            previous_phase=previous_phase,
            contact_end_reason=contact_end_reason,
        )
        diagnosis_phase = failed_phase or self._phase
        distribution, confidence = self._phase_distribution(diagnosis_phase, observation)
        should_adapt, noop_reason = self._gate(
            observation,
            failed_phase=failed_phase,
            risk=risk,
            confidence=confidence,
        )

        recent_observations = torch.stack([item.feature_vector() for item in self._history])
        actions = [item.action for item in self._history]
        recent_actions: Tensor | None = None
        if actions and all(action is not None for action in actions):
            lengths = {len(action) for action in actions if action is not None}
            if len(lengths) == 1:
                recent_actions = torch.tensor(actions, dtype=torch.float32)

        return OracleDiagnosis(
            episode_id=self.episode_id,
            instruction=self.instruction,
            phase_name=diagnosis_phase,
            phase_distribution=distribution,
            confidence=confidence,
            failure_type=failure_type,
            risk_score=risk,
            should_adapt=should_adapt,
            retrieval_phases=(diagnosis_phase,) if should_adapt else (),
            evidence=tuple(evidence),
            noop_reason=noop_reason,
            recent_observations=recent_observations,
            recent_actions=recent_actions,
            object_labels=observation.object_labels,
            action_semantics=observation.action_semantics,
        )

    def _update_contact_event(self, observation: OracleObservation) -> ContactEndReason | None:
        if (
            observation.target_contact is True
            and self._previous_target_contact is not True
            and self._contact_start is None
        ):
            self._contact_start = observation.step_index

        reason: ContactEndReason | None = None
        if self._contact_start is not None:
            if observation.stable_grasp is True:
                reason = "stable_grasp"
            elif (
                observation.object_speed is not None
                and observation.object_speed >= self.config.object_motion_speed
            ):
                reason = "object_motion"
            elif observation.target_contact is False:
                reason = "contact_lost"
            elif observation.terminal:
                reason = "episode_end"

        if reason is not None and self._contact_start is not None:
            end_step = max(observation.step_index, self._contact_start + 1)
            self._contact_events.append(ContactEvent(self._contact_start, end_step, reason))
            self._contact_start = None
        self._previous_target_contact = observation.target_contact
        return reason

    def _infer_phase(
        self,
        observation: OracleObservation,
        previous_phase: str,
        *,
        contact_started: bool = False,
    ) -> str:
        if observation.phase_hint is not None:
            return observation.phase_hint
        if observation.task_success is True:
            return "post_condition"
        if (
            previous_phase in {"engage", "manipulate", "release"}
            and observation.gripper_closed is False
            and observation.stable_grasp is not True
        ):
            return "release"
        # A real simulator can report target motion on the same physics step as
        # first contact. Preserve that step as the non-empty contact phase; the
        # following observation may transition to manipulate.
        if contact_started:
            return "contact"
        if (
            observation.object_speed is not None
            and observation.object_speed >= self.config.object_motion_speed
            and (observation.target_contact is True or observation.stable_grasp is True)
        ):
            return "manipulate"
        if observation.stable_grasp is True or (
            observation.target_contact is True and observation.gripper_closed is True
        ):
            return "engage"
        if observation.target_contact is True:
            return "contact"
        if (
            observation.eef_object_distance is not None
            and observation.eef_object_distance <= self.config.pre_contact_distance
        ):
            return "pre_contact"
        return "approach"

    def _infer_failure(
        self,
        observation: OracleObservation,
        *,
        previous_phase: str,
        contact_end_reason: ContactEndReason | None,
    ) -> tuple[str | None, str, float, list[str]]:
        if observation.task_success is True:
            return None, "none", 0.0, ["task_success"]

        evidence: list[str] = []
        failed_phase: str | None = None
        risk = 0.0

        if contact_end_reason == "contact_lost" and previous_phase == "contact":
            failed_phase = "contact"
            risk = 0.92
            evidence.append("contact_lost_before_stable_engagement")
        elif (
            previous_phase == "engage"
            and observation.target_contact is False
            and observation.stable_grasp is False
            and observation.gripper_closed is True
        ):
            failed_phase = "engage"
            risk = 0.93
            evidence.append("grasp_lost_before_object_motion")
        elif (
            previous_phase == "manipulate"
            and observation.target_contact is False
            and observation.stable_grasp is False
            and observation.gripper_closed is True
        ):
            failed_phase = "manipulate"
            risk = 0.95
            evidence.append("grasp_or_contact_lost_during_manipulation")

        if observation.failure_observed or (observation.terminal and observation.task_success is not True):
            risk = max(risk, 1.0 if observation.failure_observed else 0.95)
            if failed_phase is None:
                failed_phase = observation.phase_hint or self._phase
            evidence.append("explicit_failure" if observation.failure_observed else "terminal_without_success")

        if failed_phase is None and self._phase in self.config.phase_timeouts:
            dwell = observation.step_index - self._phase_start_step + 1
            timeout = self.config.phase_timeouts[self._phase]
            if dwell >= timeout and self._phase_is_stalled(self._phase):
                failed_phase = self._phase
                risk = 0.80
                evidence.append(f"{self._phase}_timeout_without_progress")

        if failed_phase is None:
            return None, "none", 0.0, evidence
        failure_type = observation.failure_type_hint or self._default_failure_type(failed_phase, evidence)
        if observation.predicate_violations:
            evidence.extend(f"predicate:{name}" for name in observation.predicate_violations)
        return failed_phase, failure_type, risk, evidence

    def _phase_is_stalled(self, phase: str) -> bool:
        if len(self._history) < 2:
            return False
        history = list(self._history)
        if phase == "approach":
            distances = [item.eef_object_distance for item in history]
            distances = [value for value in distances if value is not None]
            return len(distances) >= 2 and distances[0] - min(distances[1:]) < self.config.min_distance_progress
        if phase == "pre_contact":
            return all(item.target_contact is not True for item in history)
        if phase == "contact":
            return all(item.stable_grasp is not True for item in history)
        if phase == "engage":
            return all(
                item.object_speed is None or item.object_speed < self.config.object_motion_speed
                for item in history
            )
        if phase == "manipulate":
            speeds = [item.object_speed for item in history if item.object_speed is not None]
            progress = [item.task_progress for item in history if item.task_progress is not None]
            no_motion = bool(speeds) and max(speeds) < self.config.object_motion_speed
            no_progress = len(progress) < 2 or max(progress) - progress[0] < self.config.min_task_progress
            return no_motion and no_progress
        if phase == "release":
            return self._history[-1].task_success is not True
        return False

    def _phase_distribution(
        self,
        phase: str,
        observation: OracleObservation,
    ) -> tuple[Tensor, float]:
        scores = torch.full((len(PHASE_NAMES),), 0.01, dtype=torch.float32)
        index = _PHASE_TO_INDEX[phase]
        primary = 0.96 if observation.phase_hint is not None else 0.88
        scores[index] = primary
        if index > 0:
            scores[index - 1] = 0.05
        if index + 1 < len(PHASE_NAMES):
            scores[index + 1] = 0.05
        distribution = scores / scores.sum()

        available = sum(
            value is not None
            for value in (
                observation.eef_object_distance,
                observation.object_speed,
                observation.target_contact,
                observation.gripper_closed,
                observation.stable_grasp,
                observation.task_success,
            )
        ) / 6.0
        evidence_factor = 0.5 + 0.5 * available
        if observation.phase_hint is not None:
            evidence_factor = max(evidence_factor, 0.90)
        confidence = min(float(distribution[index]) * evidence_factor, 1.0)
        return distribution, confidence

    def _gate(
        self,
        observation: OracleObservation,
        *,
        failed_phase: str | None,
        risk: float,
        confidence: float,
    ) -> tuple[bool, str | None]:
        if observation.task_success is True:
            return False, "task_succeeded"
        if failed_phase is None:
            return False, "no_failure_detected"
        if risk < self.config.risk_threshold:
            return False, "risk_below_threshold"
        if confidence < self.config.confidence_threshold:
            return False, "low_phase_confidence"
        if failed_phase == "post_condition":
            return False, "post_condition_is_not_an_adaptation_phase"
        return True, None

    @staticmethod
    def _default_failure_type(phase: str, evidence: Sequence[str]) -> str:
        if phase == "contact" and any("contact_lost" in item for item in evidence):
            return "unstable_contact"
        return {
            "approach": "approach_stall",
            "pre_contact": "alignment_or_contact_miss",
            "contact": "contact_establishment_failure",
            "engage": "grasp_engagement_failure",
            "manipulate": "object_control_failure",
            "release": "release_failure",
            "post_condition": "task_predicate_failure",
        }[phase]
