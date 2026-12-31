"""Duck-typed LIBERO and RoboCasa adapters for oracle phase observations.

The adapters do not import either simulator, so MetaTTT remains installable in
lightweight environments.  They read the public observation dictionaries and
robosuite-style environment methods that both suites expose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from metattt.diagnostics.oracle import OracleObservation, PHASE_NAMES


def _vector(value: Any) -> Tensor | None:
    if value is None:
        return None
    try:
        tensor = torch.as_tensor(value, dtype=torch.float32).detach().cpu().flatten()
    except (TypeError, ValueError):
        return None
    if tensor.numel() < 3 or not torch.isfinite(tensor[:3]).all():
        return None
    return tensor[:3]


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    try:
        tensor = torch.as_tensor(value).detach().cpu().flatten()
    except (TypeError, ValueError):
        return None
    if tensor.numel() != 1:
        return None
    return bool(tensor.item())


def _optional_unit_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(torch.as_tensor(value).detach().cpu().flatten()[0])
    except (TypeError, ValueError, IndexError):
        return None
    if not math.isfinite(result):
        return None
    return min(max(result, 0.0), 1.0)


def _unwrap_env(env: Any) -> tuple[Any, ...]:
    """Return wrapper-to-base environments without following cycles."""

    result: list[Any] = []
    seen: set[int] = set()
    current = env
    while current is not None and id(current) not in seen:
        result.append(current)
        seen.add(id(current))
        next_env = getattr(current, "env", None)
        if next_env is None or next_env is current:
            break
        current = next_env
    return tuple(result)


def _first_attr(envs: Sequence[Any], name: str) -> Any:
    for env in envs:
        if hasattr(env, name):
            return getattr(env, name)
    return None


@dataclass(frozen=True, slots=True)
class SimulatorOracleAdapterConfig:
    target_object: str
    object_label: str | None = None
    action_semantics: tuple[str, ...] = ("grasp",)
    eef_position_key: str = "robot0_eef_pos"
    object_position_key: str | None = None
    object_velocity_key: str | None = None
    target_geometry_names: tuple[str, ...] = ()
    target_position_geometry_name: str | None = None
    gripper_qpos_key: str = "robot0_gripper_qpos"
    gripper_closed_threshold: float = 0.035

    def __post_init__(self) -> None:
        if not self.target_object:
            raise ValueError("target_object must be non-empty")
        if self.object_label is not None and not self.object_label:
            raise ValueError("object_label must be non-empty when provided")
        if not self.eef_position_key or not self.gripper_qpos_key:
            raise ValueError("observation keys must be non-empty")
        if isinstance(self.target_geometry_names, (str, bytes)):
            raise TypeError("target_geometry_names must be a sequence of names")
        geometry_names = tuple(self.target_geometry_names)
        if any(not isinstance(name, str) or not name for name in geometry_names):
            raise ValueError("target_geometry_names must contain non-empty strings")
        if len(set(geometry_names)) != len(geometry_names):
            raise ValueError("target_geometry_names must be unique")
        object.__setattr__(self, "target_geometry_names", geometry_names)
        if self.target_position_geometry_name is not None:
            if not self.target_position_geometry_name:
                raise ValueError("target_position_geometry_name must be non-empty")
            if self.target_position_geometry_name not in geometry_names:
                raise ValueError(
                    "target_position_geometry_name must be in target_geometry_names"
                )
        if not math.isfinite(self.gripper_closed_threshold) or self.gripper_closed_threshold < 0:
            raise ValueError("gripper_closed_threshold must be finite and non-negative")

    @property
    def resolved_object_position_key(self) -> str:
        return self.object_position_key or f"{self.target_object}_pos"

    @property
    def resolved_object_velocity_key(self) -> str:
        return self.object_velocity_key or f"{self.target_object}_vel"


class _SimulatorOracleAdapter:
    suite_name = "simulator"

    def __init__(self, config: SimulatorOracleAdapterConfig) -> None:
        self.config = config
        self._previous_object_position: dict[str, tuple[int, Tensor]] = {}

    def reset_episode(self, episode_id: str) -> None:
        self._previous_object_position.pop(episode_id, None)

    def observe(
        self,
        env: Any,
        observation: Mapping[str, Any],
        *,
        episode_id: str,
        step_index: int,
        action: Sequence[float] | Tensor | None = None,
        info: Mapping[str, Any] | None = None,
        terminal: bool = False,
        failure_observed: bool = False,
    ) -> OracleObservation:
        """Extract one validated oracle observation from a simulator step."""

        if not isinstance(observation, Mapping):
            raise TypeError("observation must be a mapping")
        info = {} if info is None else info
        if not isinstance(info, Mapping):
            raise TypeError("info must be a mapping")
        envs = _unwrap_env(env)

        eef_position = _vector(observation.get(self.config.eef_position_key))
        if eef_position is None:
            eef_position = self._eef_position_from_env(envs)
        object_position = self._target_position(envs, observation, eef_position=eef_position)

        distance: float | None = None
        if eef_position is not None and object_position is not None:
            distance = float(torch.linalg.vector_norm(eef_position - object_position))

        object_speed = self._object_speed(
            envs,
            observation,
            episode_id=episode_id,
            step_index=step_index,
            object_position=object_position,
        )
        gripper_closed = self._gripper_closed(observation, info)
        target_contact = self._target_contact(envs, info)
        stable_grasp = self._stable_grasp(envs, info)
        task_success = self._task_success(envs, info)

        phase_hint = info.get("phase_hint")
        if phase_hint is not None:
            phase_hint = str(phase_hint)
            if phase_hint not in PHASE_NAMES:
                raise ValueError(f"unknown phase_hint from {self.suite_name}: {phase_hint}")
        failure_type_hint = info.get("failure_type")
        if failure_type_hint is not None:
            failure_type_hint = str(failure_type_hint)

        violations = self._predicate_violations(info)
        return OracleObservation(
            episode_id=episode_id,
            step_index=step_index,
            eef_object_distance=distance,
            object_speed=object_speed,
            target_contact=target_contact,
            gripper_closed=gripper_closed,
            stable_grasp=stable_grasp,
            task_success=task_success,
            task_progress=_optional_unit_float(info.get("task_progress")),
            terminal=bool(terminal),
            failure_observed=bool(failure_observed),
            phase_hint=phase_hint,
            failure_type_hint=failure_type_hint,
            predicate_violations=violations,
            object_labels=(self.config.object_label or self.config.target_object,),
            action_semantics=self.config.action_semantics,
            action=action,
        )

    def _object(self, envs: Sequence[Any]) -> Any:
        for env in envs:
            for registry_name in (
                "objects",
                "objects_dict",
                "object_registry",
                "fixtures",
                "fixtures_dict",
                "fixture_registry",
            ):
                registry = getattr(env, registry_name, None)
                if isinstance(registry, Mapping) and self.config.target_object in registry:
                    return registry[self.config.target_object]
        return None

    def target_position(
        self,
        env: Any,
        observation: Mapping[str, Any],
    ) -> tuple[float, float, float] | None:
        """Return the current target or nearest goal-specific geometry position."""

        if not isinstance(observation, Mapping):
            raise TypeError("observation must be a mapping")
        envs = _unwrap_env(env)
        eef_position = _vector(observation.get(self.config.eef_position_key))
        if eef_position is None:
            eef_position = self._eef_position_from_env(envs)
        position = self._target_position(envs, observation, eef_position=eef_position)
        if position is None:
            return None
        return tuple(float(value) for value in position)

    def _target_position(
        self,
        envs: Sequence[Any],
        observation: Mapping[str, Any],
        *,
        eef_position: Tensor | None,
    ) -> Tensor | None:
        if not self.config.target_geometry_names:
            position = _vector(observation.get(self.config.resolved_object_position_key))
            if position is not None:
                return position
        return self._object_position_from_env(envs, eef_position=eef_position)

    def _robot(self, envs: Sequence[Any]) -> Any:
        robots = _first_attr(envs, "robots")
        if robots is None:
            return None
        try:
            return robots[0]
        except (IndexError, KeyError, TypeError):
            return None

    def _gripper(self, envs: Sequence[Any]) -> Any:
        robot = self._robot(envs)
        if robot is None:
            return None
        gripper = getattr(robot, "gripper", None)
        if isinstance(gripper, Mapping):
            return gripper.get("right") or next(iter(gripper.values()), None)
        return gripper

    def _eef_position_from_env(self, envs: Sequence[Any]) -> Tensor | None:
        robot = self._robot(envs)
        sim = _first_attr(envs, "sim")
        if robot is None or sim is None:
            return None
        site_ids = getattr(robot, "eef_site_id", None)
        if isinstance(site_ids, Mapping):
            site_id = site_ids.get("right") or next(iter(site_ids.values()), None)
        else:
            site_id = site_ids
        if site_id is None:
            return None
        try:
            return _vector(sim.data.site_xpos[site_id])
        except (AttributeError, IndexError, KeyError, TypeError):
            return None

    def _object_position_from_env(
        self,
        envs: Sequence[Any],
        *,
        eef_position: Tensor | None,
    ) -> Tensor | None:
        sim = _first_attr(envs, "sim")
        if sim is None:
            return None
        if self.config.target_geometry_names:
            positions: list[Tensor] = []
            geometry_names = (
                (self.config.target_position_geometry_name,)
                if self.config.target_position_geometry_name is not None
                else self.config.target_geometry_names
            )
            for geom_name in geometry_names:
                try:
                    position = _vector(sim.data.get_geom_xpos(geom_name))
                except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                    position = None
                if position is not None:
                    positions.append(position)
            if not positions:
                return None
            if eef_position is None:
                return torch.stack(positions).mean(dim=0)
            return min(
                positions,
                key=lambda position: float(
                    torch.linalg.vector_norm(eef_position - position)
                ),
            )
        body_ids = _first_attr(envs, "obj_body_id")
        if isinstance(body_ids, Mapping) and self.config.target_object in body_ids:
            try:
                return _vector(sim.data.body_xpos[body_ids[self.config.target_object]])
            except (AttributeError, IndexError, KeyError, TypeError):
                pass
        obj = self._object(envs)
        root_body = getattr(obj, "root_body", None)
        if root_body is None:
            return None
        try:
            body_id = sim.model.body_name2id(root_body)
            return _vector(sim.data.body_xpos[body_id])
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return None

    def _object_speed(
        self,
        envs: Sequence[Any],
        observation: Mapping[str, Any],
        *,
        episode_id: str,
        step_index: int,
        object_position: Tensor | None,
    ) -> float | None:
        sim = _first_attr(envs, "sim")
        if self.config.target_geometry_names and sim is not None:
            body_ids: set[int] = set()
            for geom_name in self.config.target_geometry_names:
                try:
                    geom_id = sim.model.geom_name2id(geom_name)
                    body_ids.add(int(sim.model.geom_bodyid[geom_id]))
                except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                    continue
            velocities: list[Tensor] = []
            for body_id in body_ids:
                try:
                    velocity = _vector(sim.data.cvel[body_id][3:6])
                except (AttributeError, IndexError, KeyError, TypeError):
                    velocity = None
                if velocity is not None:
                    velocities.append(velocity)
            if velocities:
                return max(float(torch.linalg.vector_norm(value)) for value in velocities)

        velocity = _vector(observation.get(self.config.resolved_object_velocity_key))
        if velocity is not None:
            return float(torch.linalg.vector_norm(velocity))

        body_ids = _first_attr(envs, "obj_body_id")
        if (
            not self.config.target_geometry_names
            and sim is not None
            and isinstance(body_ids, Mapping)
            and self.config.target_object in body_ids
        ):
            body_id = body_ids[self.config.target_object]
            try:
                get_velocity = getattr(sim.data, "get_body_xvelp")
                velocity = _vector(get_velocity(self.config.target_object))
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                velocity = None
            if velocity is None:
                try:
                    cvel = _vector(sim.data.cvel[body_id][3:6])
                    velocity = cvel
                except (AttributeError, IndexError, KeyError, TypeError):
                    velocity = None
            if velocity is not None:
                return float(torch.linalg.vector_norm(velocity))

        speed: float | None = None
        previous = self._previous_object_position.get(episode_id)
        if previous is not None and object_position is not None:
            previous_step, previous_position = previous
            delta_steps = step_index - previous_step
            if delta_steps > 0:
                control_frequency = _first_attr(envs, "control_freq")
                try:
                    control_frequency = float(control_frequency)
                except (TypeError, ValueError):
                    control_frequency = 1.0
                if not math.isfinite(control_frequency) or control_frequency <= 0:
                    control_frequency = 1.0
                speed = float(
                    torch.linalg.vector_norm(object_position - previous_position)
                    * control_frequency
                    / delta_steps
                )
        if object_position is not None:
            self._previous_object_position[episode_id] = (step_index, object_position.clone())
        return speed

    def _gripper_closed(
        self,
        observation: Mapping[str, Any],
        info: Mapping[str, Any],
    ) -> bool | None:
        direct = _optional_bool(info.get("gripper_closed"))
        if direct is not None:
            return direct
        qpos = observation.get(self.config.gripper_qpos_key)
        if qpos is None:
            return None
        try:
            tensor = torch.as_tensor(qpos, dtype=torch.float32).detach().cpu().flatten()
        except (TypeError, ValueError):
            return None
        if tensor.numel() == 0 or not torch.isfinite(tensor).all():
            return None
        return bool(tensor.abs().max() < self.config.gripper_closed_threshold)

    def _target_contact(self, envs: Sequence[Any], info: Mapping[str, Any]) -> bool | None:
        direct = _optional_bool(info.get("target_contact"))
        if direct is not None:
            return direct
        obj = self._object(envs)
        gripper = self._gripper(envs)
        target = self.config.target_geometry_names or obj
        if target is None or gripper is None:
            return None
        for env in envs:
            check_contact = getattr(env, "check_contact", None)
            if callable(check_contact):
                try:
                    return bool(check_contact(gripper, target))
                except (AttributeError, TypeError, ValueError):
                    continue
        return None

    def _stable_grasp(self, envs: Sequence[Any], info: Mapping[str, Any]) -> bool | None:
        for key in ("stable_grasp", "grasped"):
            direct = _optional_bool(info.get(key))
            if direct is not None:
                return direct
        obj = self._object(envs)
        gripper = self._gripper(envs)
        target = self.config.target_geometry_names or obj
        if target is None or gripper is None:
            return None
        geoms = (
            self.config.target_geometry_names
            if self.config.target_geometry_names
            else getattr(obj, "contact_geoms", obj)
        )
        for env in envs:
            check_grasp = getattr(env, "_check_grasp", None)
            if callable(check_grasp):
                try:
                    return bool(check_grasp(gripper, geoms))
                except (AttributeError, TypeError, ValueError):
                    continue
        return None

    def _task_success(self, envs: Sequence[Any], info: Mapping[str, Any]) -> bool | None:
        for key in ("task_success", "success"):
            direct = _optional_bool(info.get(key))
            if direct is not None:
                return direct
        for env in envs:
            check_success = getattr(env, "_check_success", None)
            if callable(check_success):
                try:
                    return bool(check_success())
                except (AttributeError, TypeError, ValueError):
                    continue
        return None

    @staticmethod
    def _predicate_violations(info: Mapping[str, Any]) -> tuple[str, ...]:
        explicit = info.get("predicate_violations", ())
        if isinstance(explicit, str):
            explicit = (explicit,)
        violations = [str(value) for value in explicit if str(value)]
        predicates = info.get("task_predicates")
        if isinstance(predicates, Mapping):
            violations.extend(str(name) for name, value in predicates.items() if not bool(value))
        return tuple(dict.fromkeys(violations))


class RoboCasaOracleAdapter(_SimulatorOracleAdapter):
    """Adapter for RoboCasa's robosuite-derived state and predicate APIs."""

    suite_name = "RoboCasa"


class LiberoOracleAdapter(_SimulatorOracleAdapter):
    """Adapter for LIBERO's robosuite-derived state and success APIs."""

    suite_name = "LIBERO"
