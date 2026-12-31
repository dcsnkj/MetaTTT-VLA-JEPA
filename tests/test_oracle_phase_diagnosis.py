import pytest
import torch

from metattt.diagnostics import (
    PHASE_NAMES,
    OracleObservation,
    OraclePhaseConfig,
    OraclePhaseMonitor,
)


def _observation(step: int, **overrides) -> OracleObservation:
    values = dict(
        episode_id="episode-1",
        step_index=step,
        eef_object_distance=0.20,
        object_speed=0.0,
        target_contact=False,
        gripper_closed=False,
        stable_grasp=False,
        task_success=False,
        object_labels=("cup",),
        action_semantics=("grasp",),
        action=(0.0, 0.0, 0.0, 1.0),
    )
    values.update(overrides)
    return OracleObservation(**values)


def test_phase_state_machine_and_contact_boundaries() -> None:
    monitor = OraclePhaseMonitor(episode_id="episode-1", instruction="grasp the cup")

    assert monitor.update(_observation(0)).phase_name == "approach"
    assert monitor.update(_observation(1, eef_object_distance=0.05)).phase_name == "pre_contact"

    contact = monitor.update(
        _observation(2, eef_object_distance=0.01, target_contact=True)
    )
    assert contact.phase_name == "contact"
    assert monitor.contact_events[0].start_step == 2
    assert monitor.contact_events[0].end_step is None

    engage = monitor.update(
        _observation(
            3,
            eef_object_distance=0.01,
            target_contact=True,
            gripper_closed=True,
            stable_grasp=True,
        )
    )
    assert engage.phase_name == "engage"
    assert monitor.contact_events[0].end_step == 3
    assert monitor.contact_events[0].end_reason == "stable_grasp"

    manipulate = monitor.update(
        _observation(
            4,
            eef_object_distance=0.02,
            object_speed=0.04,
            target_contact=True,
            gripper_closed=True,
            stable_grasp=True,
        )
    )
    assert manipulate.phase_name == "manipulate"
    assert len(monitor.contact_events) == 1

    release = monitor.update(
        _observation(
            5,
            eef_object_distance=0.05,
            target_contact=False,
            gripper_closed=False,
            stable_grasp=False,
        )
    )
    assert release.phase_name == "release"

    success = monitor.update(_observation(6, task_success=True))
    assert success.phase_name == "post_condition"
    assert not success.should_adapt
    assert success.noop_reason == "task_succeeded"


def test_first_contact_precedes_same_step_object_motion() -> None:
    monitor = OraclePhaseMonitor(episode_id="episode-1", instruction="grasp the cup")
    monitor.update(_observation(0, eef_object_distance=0.05))

    contact = monitor.update(
        _observation(
            1,
            eef_object_distance=0.01,
            object_speed=0.04,
            target_contact=True,
        )
    )
    assert contact.phase_name == "contact"
    assert monitor.contact_events[-1].start_step == 1
    assert monitor.contact_events[-1].end_step == 2
    assert monitor.contact_events[-1].end_reason == "object_motion"

    manipulate = monitor.update(
        _observation(
            2,
            eef_object_distance=0.01,
            object_speed=0.04,
            target_contact=True,
        )
    )
    assert manipulate.phase_name == "manipulate"


def test_contact_loss_triggers_only_contact_retrieval_and_builds_failure_context() -> None:
    monitor = OraclePhaseMonitor(episode_id="episode-1", instruction="grasp the cup")
    monitor.update(_observation(0, eef_object_distance=0.03))
    monitor.update(
        _observation(1, eef_object_distance=0.01, target_contact=True)
    )
    diagnosis = monitor.update(
        _observation(
            2,
            eef_object_distance=0.02,
            target_contact=False,
        )
    )

    assert diagnosis.phase_name == "contact"
    assert diagnosis.failure_type == "unstable_contact"
    assert diagnosis.should_adapt
    assert diagnosis.retrieval_phases == ("contact",)
    assert diagnosis.noop_reason is None
    assert diagnosis.confidence >= monitor.config.confidence_threshold
    assert monitor.contact_events[-1].end_reason == "contact_lost"

    context = diagnosis.to_failure_context()
    assert context.failure_type == "unstable_contact"
    assert context.object_labels == ("cup",)
    assert context.action_semantics == ("grasp",)
    assert context.recent_observations.shape == (3, 16)
    assert context.recent_actions is not None
    assert context.recent_actions.shape == (3, 4)
    assert torch.isclose(context.phase_distribution.sum(), torch.tensor(1.0))
    assert int(context.phase_distribution.argmax()) == PHASE_NAMES.index("contact")


def test_low_confidence_failure_is_noop_and_cannot_reach_retrieval() -> None:
    monitor = OraclePhaseMonitor(episode_id="episode-1", instruction="grasp the cup")
    diagnosis = monitor.update(
        OracleObservation(
            episode_id="episode-1",
            step_index=0,
            failure_observed=True,
        )
    )

    assert not diagnosis.should_adapt
    assert diagnosis.retrieval_phases == ()
    assert diagnosis.noop_reason == "low_phase_confidence"
    assert diagnosis.confidence < monitor.config.confidence_threshold
    assert torch.isclose(diagnosis.phase_distribution.sum(), torch.tensor(1.0))
    with pytest.raises(RuntimeError, match="no-op"):
        diagnosis.to_failure_context()


def test_grasp_loss_before_object_motion_is_engage_failure() -> None:
    monitor = OraclePhaseMonitor(episode_id="episode-1", instruction="grasp the cup")
    monitor.update(_observation(0, eef_object_distance=0.01, target_contact=True))
    monitor.update(
        _observation(
            1,
            eef_object_distance=0.01,
            target_contact=True,
            gripper_closed=True,
            stable_grasp=True,
        )
    )
    diagnosis = monitor.update(
        _observation(
            2,
            eef_object_distance=0.02,
            target_contact=False,
            gripper_closed=True,
            stable_grasp=False,
        )
    )

    assert diagnosis.should_adapt
    assert diagnosis.phase_name == "engage"
    assert diagnosis.failure_type == "grasp_engagement_failure"
    assert diagnosis.retrieval_phases == ("engage",)
    assert "grasp_lost_before_object_motion" in diagnosis.evidence


def test_approach_stall_can_trigger_without_terminal_success_label() -> None:
    config = OraclePhaseConfig(
        history_size=4,
        phase_timeouts={"approach": 3},
        min_distance_progress=0.01,
    )
    monitor = OraclePhaseMonitor(
        episode_id="episode-1",
        instruction="reach the cup",
        config=config,
    )

    monitor.update(_observation(0, eef_object_distance=0.30))
    monitor.update(_observation(1, eef_object_distance=0.299))
    diagnosis = monitor.update(_observation(2, eef_object_distance=0.298))

    assert diagnosis.should_adapt
    assert diagnosis.phase_name == "approach"
    assert diagnosis.failure_type == "approach_stall"
    assert diagnosis.retrieval_phases == ("approach",)
    assert "approach_timeout_without_progress" in diagnosis.evidence


def test_wrong_object_or_noncontact_state_does_not_emit_contact_failure() -> None:
    monitor = OraclePhaseMonitor(episode_id="episode-1", instruction="grasp the cup")
    diagnosis = monitor.update(
        _observation(
            0,
            eef_object_distance=0.02,
            target_contact=False,
            failure_observed=False,
            predicate_violations=("distractor_contact",),
        )
    )

    assert diagnosis.phase_name == "pre_contact"
    assert not diagnosis.should_adapt
    assert diagnosis.retrieval_phases == ()
    assert monitor.contact_events == ()


def test_episode_reset_prevents_history_and_contact_state_leakage() -> None:
    monitor = OraclePhaseMonitor(episode_id="episode-1", instruction="grasp the cup")
    monitor.update(_observation(0, target_contact=True, eef_object_distance=0.01))
    assert monitor.contact_events

    monitor.reset_episode(episode_id="episode-2", instruction="push the bowl")
    diagnosis = monitor.update(
        OracleObservation(
            episode_id="episode-2",
            step_index=0,
            eef_object_distance=0.4,
            object_speed=0.0,
            target_contact=False,
            gripper_closed=False,
            stable_grasp=False,
            task_success=False,
        )
    )

    assert diagnosis.recent_observations.shape[0] == 1
    assert monitor.contact_events == ()


def test_observation_rejects_unknown_phase_and_nonmonotonic_steps() -> None:
    with pytest.raises(ValueError, match="unknown phase_hint"):
        _observation(0, phase_hint="transport")

    monitor = OraclePhaseMonitor(episode_id="episode-1", instruction="grasp the cup")
    monitor.update(_observation(1))
    with pytest.raises(ValueError, match="increase strictly"):
        monitor.update(_observation(1))
