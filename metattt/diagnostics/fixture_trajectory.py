"""Deterministic, simulator-agnostic trajectory helpers for slide fixtures.

This module exists to validate privileged fixture signals and phase transitions.
It is deliberately not a learned policy and must not be used as evidence of
MetaTTT task-performance gains.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class FixtureGeometry:
    """Minimal world-space collision geometry needed for handle selection."""

    name: str
    position: np.ndarray
    rotation: np.ndarray
    half_size: np.ndarray
    geom_type: str = "box"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("fixture geometry name must be non-empty")
        position = np.asarray(self.position, dtype=np.float64)
        rotation = np.asarray(self.rotation, dtype=np.float64)
        half_size = np.asarray(self.half_size, dtype=np.float64)
        if position.shape != (3,) or half_size.shape != (3,):
            raise ValueError("position and half_size must have shape [3]")
        if rotation.shape != (3, 3):
            raise ValueError("rotation must have shape [3,3]")
        if not np.isfinite(position).all() or not np.isfinite(rotation).all():
            raise ValueError("fixture geometry pose must be finite")
        if not np.isfinite(half_size).all() or np.any(half_size <= 0):
            raise ValueError("fixture geometry half_size must be finite and positive")
        object.__setattr__(self, "position", position.copy())
        object.__setattr__(self, "rotation", rotation.copy())
        object.__setattr__(self, "half_size", half_size.copy())

    @property
    def world_half_extents(self) -> np.ndarray:
        """Axis-aligned world half extents for an oriented box."""

        return np.abs(self.rotation) @ self.half_size

    @property
    def longest_world_axis(self) -> np.ndarray:
        """World direction of the geometry's longest local half-axis."""

        return self.rotation[:, int(np.argmax(self.half_size))].copy()


def _unit(vector: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite vector with shape [3]")
    norm = float(np.linalg.norm(value))
    if norm <= 1e-8:
        raise ValueError(f"{name} must be non-zero")
    return value / norm


def open_slide_direction(
    world_axis: Sequence[float] | np.ndarray,
    *,
    qpos: float,
    joint_range: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Return the world direction toward the slide endpoint farthest from qpos."""

    axis = _unit(world_axis, name="world_axis")
    limits = np.asarray(joint_range, dtype=np.float64)
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] > limits[1]:
        raise ValueError("joint_range must be a finite ordered pair")
    if not math.isfinite(qpos):
        raise ValueError("qpos must be finite")
    deltas = limits - float(qpos)
    selected = float(deltas[int(np.argmax(np.abs(deltas)))])
    if abs(selected) <= 1e-8:
        raise ValueError("slide joint has no available travel from qpos")
    return axis * math.copysign(1.0, selected)


def select_slide_handle_geometry(
    geometries: Sequence[FixtureGeometry],
    *,
    pull_direction: Sequence[float] | np.ndarray,
    front_band: float = 0.025,
) -> FixtureGeometry:
    """Select a front-most, elongated collision box as a drawer handle.

    The front band first excludes drawer panels behind the accessible surface.
    The remaining candidates are ranked by transverse length relative to depth
    along the pull direction, which favors a graspable bar over its mounting
    posts.  Ties are deterministic by geometry name.
    """

    if not geometries:
        raise ValueError("at least one fixture geometry is required")
    if not math.isfinite(front_band) or front_band < 0:
        raise ValueError("front_band must be finite and non-negative")
    direction = _unit(pull_direction, name="pull_direction")
    projections = [float(np.dot(item.position, direction)) for item in geometries]
    front = max(projections)
    candidates = [
        item
        for item, projection in zip(geometries, projections)
        if front - projection <= front_band + 1e-12
    ]

    def score(item: FixtureGeometry) -> tuple[float, float, float, str]:
        extents = item.world_half_extents
        pull_extent = float(np.dot(np.abs(direction), extents))
        longest_transverse = max(
            float(np.linalg.norm(np.cross(direction, item.rotation[:, axis])))
            * float(item.half_size[axis])
            for axis in range(3)
        )
        elongation = longest_transverse / max(pull_extent, 1e-8)
        accessibility = float(np.dot(item.position, direction))
        volume = float(np.prod(item.half_size))
        return (-elongation, -accessibility, volume, item.name)

    return min(candidates, key=score)


def handle_grasp_orientation(
    handle_axis: Sequence[float] | np.ndarray,
    *,
    pull_direction: Sequence[float] | np.ndarray,
    current_x_axis: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Build an EEF frame for a front grasp of an elongated drawer handle.

    EEF local x follows the handle, local z points into the fixture, and local
    y becomes the transverse constraint direction.  This orientation produced
    the validated LIBERO handle pull; stable finger-pad grasp is not assumed.
    """

    pull = _unit(pull_direction, name="pull_direction")
    tool_z = -pull
    raw_x = np.asarray(handle_axis, dtype=np.float64)
    raw_x = raw_x - tool_z * float(np.dot(raw_x, tool_z))
    tool_x = _unit(raw_x, name="handle_axis perpendicular to pull_direction")
    if current_x_axis is not None:
        current_x = _unit(current_x_axis, name="current_x_axis")
        if float(np.dot(tool_x, current_x)) < 0:
            tool_x = -tool_x
    tool_y = _unit(np.cross(tool_z, tool_x), name="tool_y")
    result = np.column_stack((tool_x, tool_y, tool_z))
    if np.linalg.det(result) < 0.999:
        raise ValueError("constructed grasp orientation is not right-handed")
    return result


def project_grasp_point_on_handle(
    geometry: FixtureGeometry,
    eef_position: Sequence[float] | np.ndarray,
    *,
    end_margin: float = 0.006,
) -> tuple[np.ndarray, np.ndarray]:
    """Project the EEF onto the usable interior of an elongated handle bar.

    Returns the world grasp point and its fixed offset from the geometry center.
    The offset can be reused while a slide joint translates the geometry.
    """

    if not math.isfinite(end_margin) or end_margin < 0:
        raise ValueError("end_margin must be finite and non-negative")
    eef = np.asarray(eef_position, dtype=np.float64)
    if eef.shape != (3,) or not np.isfinite(eef).all():
        raise ValueError("eef_position must be a finite vector with shape [3]")
    longest_index = int(np.argmax(geometry.half_size))
    half_length = float(geometry.half_size[longest_index])
    usable_half_length = max(half_length - end_margin, 0.0)
    axis = _unit(geometry.rotation[:, longest_index], name="handle long axis")
    along = float(np.dot(eef - geometry.position, axis))
    offset = axis * float(np.clip(along, -usable_half_length, usable_half_length))
    return geometry.position + offset, offset


def rotation_delta_axis_angle(desired: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Axis-angle world rotation which left-multiplies current into desired."""

    desired = np.asarray(desired, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    if desired.shape != (3, 3) or current.shape != (3, 3):
        raise ValueError("desired and current rotations must have shape [3,3]")
    relative = desired @ current.T
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(cosine)
    if angle <= 1e-8:
        return np.zeros(3, dtype=np.float64)
    if math.pi - angle <= 1e-5:
        values, vectors = np.linalg.eigh((relative + np.eye(3)) * 0.5)
        axis = vectors[:, int(np.argmax(values))]
        axis = _unit(axis, name="pi rotation axis")
    else:
        axis = np.array(
            [
                relative[2, 1] - relative[1, 2],
                relative[0, 2] - relative[2, 0],
                relative[1, 0] - relative[0, 1],
            ],
            dtype=np.float64,
        ) / (2.0 * math.sin(angle))
    return axis * angle


@dataclass(frozen=True, slots=True)
class SlideTrajectoryConfig:
    settle_steps: int = 10
    pregrasp_offset: float = 0.10
    pregrasp_tolerance: float = 0.05
    contact_offset: float = 0.005
    position_tolerance: float = 0.02
    orientation_tolerance: float = 0.10
    close_steps: int = 12
    pull_steps: int = 60
    pull_distance: float = 0.12
    required_joint_travel: float = 0.03
    max_regrasp_attempts: int = 3
    contact_loss_patience: int = 5
    position_action_scale: float = 0.05
    orientation_action_scale: float = 0.5

    def __post_init__(self) -> None:
        integer_values = (
            self.settle_steps,
            self.close_steps,
            self.pull_steps,
            self.contact_loss_patience,
        )
        if any(value < 1 for value in integer_values):
            raise ValueError("trajectory step counts must be positive")
        if self.max_regrasp_attempts < 0:
            raise ValueError("max_regrasp_attempts must be non-negative")
        positive_values = (
            self.pregrasp_offset,
            self.pregrasp_tolerance,
            self.position_tolerance,
            self.orientation_tolerance,
            self.pull_distance,
            self.required_joint_travel,
            self.position_action_scale,
            self.orientation_action_scale,
        )
        if any(not math.isfinite(value) or value <= 0 for value in positive_values):
            raise ValueError("trajectory scales and tolerances must be finite and positive")
        if not math.isfinite(self.contact_offset) or self.contact_offset < 0:
            raise ValueError("contact_offset must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class SlideTrajectoryStep:
    action: np.ndarray
    mode: str
    next_mode: str
    position_error: float
    orientation_error: float
    joint_travel: float
    regrasp_count: int


class SlideFixtureTrajectory:
    """Small deterministic state machine for a front-grasp drawer smoke."""

    MODES = ("settle", "pregrasp", "align", "advance", "close", "pull", "done")

    def __init__(
        self,
        *,
        pull_direction: Sequence[float] | np.ndarray,
        desired_orientation: np.ndarray,
        initial_joint_qpos: float,
        config: SlideTrajectoryConfig | None = None,
    ) -> None:
        self.pull_direction = _unit(pull_direction, name="pull_direction")
        self.desired_orientation = np.asarray(desired_orientation, dtype=np.float64)
        if self.desired_orientation.shape != (3, 3):
            raise ValueError("desired_orientation must have shape [3,3]")
        if not math.isfinite(initial_joint_qpos):
            raise ValueError("initial_joint_qpos must be finite")
        self.initial_joint_qpos = float(initial_joint_qpos)
        self.config = config or SlideTrajectoryConfig()
        self.mode = "settle"
        self.mode_step = 0
        self.contact_seen = False
        self.cycle_contact_seen = False
        self.contact_lost_steps = 0
        self.regrasp_count = 0
        self.pull_start_eef: np.ndarray | None = None

    def step(
        self,
        *,
        eef_position: Sequence[float] | np.ndarray,
        eef_rotation: np.ndarray,
        target_position: Sequence[float] | np.ndarray,
        target_contact: bool,
        joint_qpos: float,
    ) -> SlideTrajectoryStep:
        eef = np.asarray(eef_position, dtype=np.float64)
        target = np.asarray(target_position, dtype=np.float64)
        rotation = np.asarray(eef_rotation, dtype=np.float64)
        if eef.shape != (3,) or target.shape != (3,) or rotation.shape != (3, 3):
            raise ValueError("EEF and target poses have invalid shapes")
        if not np.isfinite(eef).all() or not np.isfinite(target).all():
            raise ValueError("EEF and target positions must be finite")
        if not math.isfinite(joint_qpos):
            raise ValueError("joint_qpos must be finite")
        self.contact_seen = self.contact_seen or bool(target_contact)
        self.cycle_contact_seen = self.cycle_contact_seen or bool(target_contact)
        if self.mode == "pull":
            self.contact_lost_steps = (
                0 if target_contact else self.contact_lost_steps + 1
            )
        joint_travel = abs(float(joint_qpos) - self.initial_joint_qpos)

        if self.mode == "settle" and self.mode_step >= self.config.settle_steps:
            self._transition("pregrasp")
        action_mode = self.mode

        desired_position = target + self.pull_direction * self.config.pregrasp_offset
        if self.mode in {"advance", "close"}:
            desired_position = target + self.pull_direction * self.config.contact_offset
        elif self.mode == "pull":
            if self.pull_start_eef is None:
                self.pull_start_eef = eef.copy()
            progress = min((self.mode_step + 1) / self.config.pull_steps, 1.0)
            desired_position = (
                self.pull_start_eef
                + self.pull_direction * self.config.pull_distance * progress
            )
        elif self.mode == "done":
            desired_position = eef.copy()

        position_error_vector = desired_position - eef
        position_error = float(np.linalg.norm(position_error_vector))
        rotation_error = rotation_delta_axis_angle(self.desired_orientation, rotation)
        orientation_error = float(np.linalg.norm(rotation_error))
        action = np.zeros(7, dtype=np.float32)
        action[-1] = 1.0 if self.mode in {"close", "pull", "done"} else -1.0

        if self.mode == "pregrasp":
            action[:3] = np.clip(
                position_error_vector / self.config.position_action_scale,
                -1.0,
                1.0,
            )
            if position_error <= self.config.pregrasp_tolerance:
                self._transition("align")
        elif self.mode == "align":
            action[:3] = np.clip(
                position_error_vector / self.config.position_action_scale,
                -0.35,
                0.35,
            )
            action[3:6] = np.clip(
                rotation_error / self.config.orientation_action_scale,
                -1.0,
                1.0,
            )
            if orientation_error <= self.config.orientation_tolerance:
                self._transition("advance")
        elif self.mode in {"advance", "close", "pull"}:
            action[:3] = np.clip(
                position_error_vector / self.config.position_action_scale,
                -0.45 if self.mode != "pull" else -0.55,
                0.45 if self.mode != "pull" else 0.55,
            )
            action[3:6] = np.clip(
                rotation_error / self.config.orientation_action_scale,
                -0.35,
                0.35,
            )
            if self.mode == "advance" and (
                target_contact or position_error <= self.config.position_tolerance
            ):
                self._transition("close")
            elif self.mode == "close" and self.mode_step >= self.config.close_steps - 1:
                if self.cycle_contact_seen:
                    self._transition("pull")
            elif self.mode == "pull":
                if joint_travel >= self.config.required_joint_travel:
                    self._transition("done")
                elif (
                    self.contact_lost_steps >= self.config.contact_loss_patience
                    or self.mode_step >= self.config.pull_steps - 1
                ):
                    if self.regrasp_count < self.config.max_regrasp_attempts:
                        self.regrasp_count += 1
                        self.cycle_contact_seen = False
                        self.contact_lost_steps = 0
                        self._transition("pregrasp")
                    else:
                        self._transition("done")

        result = SlideTrajectoryStep(
            action=action,
            mode=action_mode,
            next_mode=self.mode,
            position_error=position_error,
            orientation_error=orientation_error,
            joint_travel=joint_travel,
            regrasp_count=self.regrasp_count,
        )
        self.mode_step += 1
        return result

    def _transition(self, mode: str) -> None:
        if mode not in self.MODES:
            raise ValueError(f"unknown trajectory mode: {mode}")
        self.mode = mode
        # ``step`` increments once after producing the current action.  Start at
        # -1 so the newly entered mode begins at zero on the next call.
        self.mode_step = -1
        if mode == "pull":
            self.pull_start_eef = None
