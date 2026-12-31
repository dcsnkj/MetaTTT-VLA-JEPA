from __future__ import annotations

import numpy as np
import pytest

from metattt.evaluation.libero_policy import (
    LiberoActionChunkBuffer,
    LiberoContactActionPerturbation,
    libero_policy_state,
    libero_step_signals,
    quaternion_to_axis_angle,
    rotate_libero_image,
    to_libero_simulator_action,
    unnormalize_libero_action_chunk,
)


def _stats() -> dict[str, list[float] | list[bool]]:
    return {
        "min": [-2.0, -1.0, 0.0, -4.0, -5.0, -6.0, 0.0],
        "max": [2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 1.0],
        "mask": [True, True, True, True, True, True, False],
    }


def test_state_matches_libero_eight_dimension_contract() -> None:
    observation = {
        "robot0_eef_pos": [1.0, 2.0, 3.0],
        "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
        "robot0_gripper_qpos": [0.02, -0.02],
    }
    state = libero_policy_state(observation)
    np.testing.assert_allclose(state, [1, 2, 3, 0, 0, 0, 0.02, -0.02])
    assert state.dtype == np.float32


def test_quaternion_conversion_does_not_modify_input() -> None:
    quaternion = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    before = quaternion.copy()
    np.testing.assert_allclose(quaternion_to_axis_angle(quaternion), [0, 0, np.pi])
    np.testing.assert_array_equal(quaternion, before)


def test_camera_rotation_is_contiguous_uint8() -> None:
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    rotated = rotate_libero_image(image)
    np.testing.assert_array_equal(rotated, image[::-1, ::-1])
    assert rotated.flags.c_contiguous


def test_action_unnormalization_uses_min_max_and_binary_gripper() -> None:
    normalized = np.array(
        [[-1.0, 0.0, 1.0, 0.5, -0.5, 2.0, 0.49], [1, 1, -1, 0, 0, -2, 0.5]],
        dtype=np.float32,
    )
    original = normalized.copy()
    output = unnormalize_libero_action_chunk(normalized, _stats())
    np.testing.assert_allclose(
        output[0], [-2.0, 1.0, 4.0, 2.0, -2.5, 6.0, 0.0]
    )
    np.testing.assert_allclose(output[1], [2.0, 3.0, 0.0, 0.0, 0.0, -6.0, 1.0])
    np.testing.assert_array_equal(normalized, original)


def test_simulator_gripper_mapping() -> None:
    closed = to_libero_simulator_action([0, 0, 0, 0, 0, 0, 0])
    opened = to_libero_simulator_action([0, 0, 0, 0, 0, 0, 1])
    assert closed[-1] == 1.0
    assert opened[-1] == -1.0


def test_chunk_buffer_requires_fresh_chunk_only_at_boundaries() -> None:
    buffer = LiberoActionChunkBuffer(chunk_size=2, action_statistics=_stats())
    chunk_a = np.zeros((2, 7), dtype=np.float32)
    chunk_b = np.ones((2, 7), dtype=np.float32)

    assert buffer.needs_inference
    first = buffer.consume(chunk_a)
    assert first.inference_step and first.chunk_offset == 0
    assert not buffer.needs_inference
    with pytest.raises(ValueError, match="only allowed"):
        buffer.consume(chunk_b)
    second = buffer.consume()
    assert not second.inference_step and second.chunk_offset == 1
    assert buffer.needs_inference
    third = buffer.consume(chunk_b)
    assert third.inference_step and third.chunk_offset == 0


def test_chunk_buffer_rejects_missing_or_wrong_shape() -> None:
    buffer = LiberoActionChunkBuffer(chunk_size=2, action_statistics=_stats())
    with pytest.raises(ValueError, match="fresh normalized chunk"):
        buffer.consume()
    with pytest.raises(ValueError, match="shape"):
        buffer.consume(np.zeros((1, 7), dtype=np.float32))


def test_chunk_buffer_discards_stale_actions_after_committed_ttt() -> None:
    buffer = LiberoActionChunkBuffer(chunk_size=3, action_statistics=_stats())
    chunk = np.zeros((3, 7), dtype=np.float32)
    buffer.consume(chunk)
    buffer.consume()

    buffer.discard_pending_chunk()

    assert buffer.next_step == 3
    assert buffer.needs_inference
    with pytest.raises(RuntimeError, match="not been initialized"):
        buffer.consume()
    fresh = buffer.consume(chunk)
    assert fresh.chunk_offset == 0
    assert fresh.inference_step


def test_contact_hold_perturbation_activates_after_observed_contact_once() -> None:
    perturbation = LiberoContactActionPerturbation(
        mode="hold_closed_after_contact",
        steps=2,
    )
    policy_action = np.asarray(
        [0.4, -0.2, 0.1, 0.3, 0.2, -0.1, -1.0],
        dtype=np.float32,
    )

    before = perturbation.apply(4, policy_action)
    assert not before.applied
    np.testing.assert_array_equal(before.action, policy_action)
    perturbation.observe(4, target_contact=True)
    first = perturbation.apply(5, policy_action)
    second = perturbation.apply(6, policy_action)
    after = perturbation.apply(7, policy_action)

    assert first.applied and first.application_index == 0
    assert second.applied and second.application_index == 1
    assert first.source_contact_policy_step == 4
    np.testing.assert_array_equal(first.action, [0, 0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(second.action, [0, 0, 0, 0, 0, 0, 1])
    assert not after.applied
    np.testing.assert_array_equal(after.action, policy_action)
    np.testing.assert_allclose(
        policy_action,
        [0.4, -0.2, 0.1, 0.3, 0.2, -0.1, -1.0],
    )

    perturbation.observe(9, target_contact=True)
    assert not perturbation.apply(10, policy_action).applied
    assert perturbation.as_report_dict() == {
        "mode": "hold_closed_after_contact",
        "configured_steps": 2,
        "source_contact_policy_step": 4,
        "applied_policy_steps": [5, 6],
    }


def test_contact_open_hold_uses_libero_open_command_without_mutating_policy_action() -> None:
    perturbation = LiberoContactActionPerturbation(
        mode="hold_open_after_contact",
        steps=3,
    )
    policy_action = np.asarray(
        [0.4, -0.2, 0.1, 0.3, 0.2, -0.1, 1.0],
        dtype=np.float32,
    )
    policy_action_before = policy_action.copy()

    perturbation.observe(8, target_contact=True)
    applications = [perturbation.apply(step, policy_action) for step in (9, 10, 11)]

    for index, application in enumerate(applications):
        assert application.applied
        assert application.application_index == index
        assert application.source_contact_policy_step == 8
        np.testing.assert_array_equal(
            application.action,
            [0, 0, 0, 0, 0, 0, -1],
        )
    np.testing.assert_array_equal(policy_action, policy_action_before)

    perturbation.observe(12, target_contact=True)
    after = perturbation.apply(13, policy_action)
    assert not after.applied
    np.testing.assert_array_equal(after.action, policy_action)
    assert perturbation.as_report_dict() == {
        "mode": "hold_open_after_contact",
        "configured_steps": 3,
        "source_contact_policy_step": 8,
        "applied_policy_steps": [9, 10, 11],
    }


def test_stable_grasp_open_hold_waits_for_contact_and_stable_grasp() -> None:
    perturbation = LiberoContactActionPerturbation(
        mode="hold_open_after_contact_and_stable_grasp",
        steps=2,
    )
    policy_action = np.ones(7, dtype=np.float32)

    perturbation.observe(4, target_contact=True, stable_grasp=False)
    assert not perturbation.apply(5, policy_action).applied
    perturbation.observe(5, target_contact=False, stable_grasp=True)
    assert not perturbation.apply(6, policy_action).applied
    perturbation.observe(6, target_contact=True, stable_grasp=True)
    first = perturbation.apply(7, policy_action)
    second = perturbation.apply(8, policy_action)

    assert first.applied and second.applied
    assert first.source_contact_policy_step == 6
    np.testing.assert_array_equal(first.action, [0, 0, 0, 0, 0, 0, -1])
    assert perturbation.as_report_dict() == {
        "mode": "hold_open_after_contact_and_stable_grasp",
        "configured_steps": 2,
        "source_contact_policy_step": 6,
        "applied_policy_steps": [7, 8],
    }


def test_contact_perturbation_none_and_invalid_configs() -> None:
    passthrough = LiberoContactActionPerturbation()
    passthrough.observe(0, target_contact=True)
    result = passthrough.apply(1, np.arange(7, dtype=np.float32))
    assert not result.applied
    assert result.source_contact_policy_step is None
    np.testing.assert_array_equal(result.action, np.arange(7, dtype=np.float32))

    with pytest.raises(ValueError, match="positive steps"):
        LiberoContactActionPerturbation(mode="hold_closed_after_contact", steps=0)
    with pytest.raises(ValueError, match="positive steps"):
        LiberoContactActionPerturbation(mode="hold_open_after_contact", steps=0)
    with pytest.raises(ValueError, match="must be zero"):
        LiberoContactActionPerturbation(mode="none", steps=1)


class _InnerEnvironment:
    def __init__(self, success: bool) -> None:
        self.success = success

    def _check_success(self) -> bool:
        return self.success


class _Wrapper:
    def __init__(self, success: bool) -> None:
        self.env = _InnerEnvironment(success)


def test_task_predicate_is_canonical_even_when_done_disagrees() -> None:
    signals = libero_step_signals(_Wrapper(False), reward=1.0, done=True)
    assert signals.done
    assert signals.reward == 1.0
    assert not signals.task_predicate
    assert not signals.success


def test_success_predicate_can_be_true_when_ignore_done_is_enabled() -> None:
    signals = libero_step_signals(_Wrapper(True), reward=1.0, done=False)
    assert signals.success
    assert not signals.done
