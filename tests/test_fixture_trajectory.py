import math

import numpy as np
import pytest

from metattt.diagnostics import (
    FixtureGeometry,
    SlideFixtureTrajectory,
    SlideTrajectoryConfig,
    handle_grasp_orientation,
    open_slide_direction,
    project_grasp_point_on_handle,
    rotation_delta_axis_angle,
    select_slide_handle_geometry,
)


def _geometry(
    name: str,
    position: tuple[float, float, float],
    half_size: tuple[float, float, float],
) -> FixtureGeometry:
    return FixtureGeometry(
        name=name,
        position=np.array(position),
        rotation=np.eye(3),
        half_size=np.array(half_size),
    )


def test_slide_open_direction_uses_endpoint_with_most_available_travel() -> None:
    direction = open_slide_direction(
        [0.0, -1.0, 0.0],
        qpos=0.0,
        joint_range=[-0.16, 0.01],
    )

    np.testing.assert_allclose(direction, [0.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="no available travel"):
        open_slide_direction([1.0, 0.0, 0.0], qpos=0.0, joint_range=[0.0, 0.0])


def test_handle_selector_prefers_front_bar_over_posts_and_recessed_panel() -> None:
    geometries = (
        _geometry("left_post", (0.0, 0.98, 0.0), (0.006, 0.010, 0.006)),
        _geometry("handle_bar", (0.0, 1.0, 0.0), (0.050, 0.006, 0.008)),
        _geometry("right_post", (0.1, 0.98, 0.0), (0.006, 0.010, 0.006)),
        _geometry("wide_panel", (0.0, 0.96, 0.0), (0.12, 0.002, 0.10)),
    )

    selected = select_slide_handle_geometry(
        geometries,
        pull_direction=[0.0, 1.0, 0.0],
        front_band=0.025,
    )

    assert selected.name == "handle_bar"


def test_handle_orientation_points_tool_into_fixture_and_closes_across_bar() -> None:
    orientation = handle_grasp_orientation(
        [1.0, 0.0, 0.0],
        pull_direction=[0.0, 1.0, 0.0],
        current_x_axis=[1.0, 0.0, 0.0],
    )

    np.testing.assert_allclose(orientation[:, 0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(orientation[:, 1], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(orientation[:, 2], [0.0, -1.0, 0.0])
    np.testing.assert_allclose(orientation.T @ orientation, np.eye(3), atol=1e-12)
    assert np.linalg.det(orientation) == pytest.approx(1.0)


def test_grasp_point_projects_to_handle_interior_and_returns_reusable_offset() -> None:
    handle = _geometry("handle", (0.0, 0.0, 1.0), (0.05, 0.006, 0.008))

    point, offset = project_grasp_point_on_handle(
        handle,
        [0.2, 0.1, 1.2],
        end_margin=0.01,
    )

    np.testing.assert_allclose(offset, [0.04, 0.0, 0.0])
    np.testing.assert_allclose(point, [0.04, 0.0, 1.0])


def test_axis_angle_delta_matches_left_multiplication_contract() -> None:
    desired = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ]
    )

    delta = rotation_delta_axis_angle(desired, np.eye(3))

    np.testing.assert_allclose(delta, [math.pi / 2, 0.0, 0.0], atol=1e-7)


def test_slide_state_machine_requires_contact_before_pull_and_stops_on_joint_travel() -> None:
    config = SlideTrajectoryConfig(
        settle_steps=1,
        pregrasp_offset=0.1,
        contact_offset=0.0,
        close_steps=1,
        pull_steps=3,
        pull_distance=0.12,
        required_joint_travel=0.03,
    )
    trajectory = SlideFixtureTrajectory(
        pull_direction=[0.0, 1.0, 0.0],
        desired_orientation=np.eye(3),
        initial_joint_qpos=0.0,
        config=config,
    )
    target = np.zeros(3)

    first = trajectory.step(
        eef_position=[0.0, 0.1, 0.0],
        eef_rotation=np.eye(3),
        target_position=target,
        target_contact=False,
        joint_qpos=0.0,
    )
    assert first.mode == "settle"
    np.testing.assert_allclose(first.action[:6], np.zeros(6))
    assert first.action[-1] == -1.0

    assert trajectory.step(
        eef_position=[0.0, 0.1, 0.0],
        eef_rotation=np.eye(3),
        target_position=target,
        target_contact=False,
        joint_qpos=0.0,
    ).next_mode == "align"
    assert trajectory.step(
        eef_position=[0.0, 0.1, 0.0],
        eef_rotation=np.eye(3),
        target_position=target,
        target_contact=False,
        joint_qpos=0.0,
    ).next_mode == "advance"
    assert trajectory.step(
        eef_position=target,
        eef_rotation=np.eye(3),
        target_position=target,
        target_contact=True,
        joint_qpos=0.0,
    ).next_mode == "close"

    close = trajectory.step(
        eef_position=target,
        eef_rotation=np.eye(3),
        target_position=target,
        target_contact=True,
        joint_qpos=0.0,
    )
    assert close.next_mode == "pull"
    assert close.action[-1] == 1.0

    done = trajectory.step(
        eef_position=target,
        eef_rotation=np.eye(3),
        target_position=target,
        target_contact=True,
        joint_qpos=-0.04,
    )
    assert done.next_mode == "done"
    assert done.joint_travel == pytest.approx(0.04)


def test_slide_state_machine_never_pulls_without_contact() -> None:
    config = SlideTrajectoryConfig(settle_steps=1, close_steps=1, pull_steps=1)
    trajectory = SlideFixtureTrajectory(
        pull_direction=[0.0, 1.0, 0.0],
        desired_orientation=np.eye(3),
        initial_joint_qpos=0.0,
        config=config,
    )
    trajectory.mode = "close"
    trajectory.mode_step = 0

    result = trajectory.step(
        eef_position=[0.0, 0.0, 0.0],
        eef_rotation=np.eye(3),
        target_position=[0.0, 0.0, 0.0],
        target_contact=False,
        joint_qpos=0.0,
    )

    assert result.mode == "close"
    assert not trajectory.contact_seen


def test_slide_state_machine_regrasp_is_bounded_after_contact_loss() -> None:
    config = SlideTrajectoryConfig(
        settle_steps=1,
        close_steps=1,
        pull_steps=10,
        required_joint_travel=0.1,
        max_regrasp_attempts=1,
        contact_loss_patience=2,
    )
    trajectory = SlideFixtureTrajectory(
        pull_direction=[0.0, 1.0, 0.0],
        desired_orientation=np.eye(3),
        initial_joint_qpos=0.0,
        config=config,
    )
    trajectory.mode = "pull"
    trajectory.cycle_contact_seen = True

    first = trajectory.step(
        eef_position=[0.0, 0.0, 0.0],
        eef_rotation=np.eye(3),
        target_position=[0.0, 0.0, 0.0],
        target_contact=False,
        joint_qpos=-0.02,
    )
    second = trajectory.step(
        eef_position=[0.0, 0.0, 0.0],
        eef_rotation=np.eye(3),
        target_position=[0.0, 0.0, 0.0],
        target_contact=False,
        joint_qpos=-0.02,
    )

    assert first.next_mode == "pull"
    assert second.next_mode == "pregrasp"
    assert second.regrasp_count == 1
    assert not trajectory.cycle_contact_seen
