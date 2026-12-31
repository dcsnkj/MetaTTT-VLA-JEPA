import pytest
import torch

from metattt.diagnostics import (
    OracleObservation,
    OraclePhaseMonitor,
    phase_query_from_oracle_diagnosis,
)


def _monitor() -> OraclePhaseMonitor:
    return OraclePhaseMonitor(
        episode_id="episode-1",
        instruction="grasp the cup",
    )


def _state(step: int, *, contact: bool, failure: bool = False) -> OracleObservation:
    return OracleObservation(
        episode_id="episode-1",
        step_index=step,
        eef_object_distance=0.01,
        object_speed=0.0,
        target_contact=contact,
        gripper_closed=False,
        stable_grasp=False,
        task_success=False,
        failure_observed=failure,
        object_labels=("cup",),
        action_semantics=("grasp",),
    )


def test_accepted_contact_diagnosis_builds_only_contact_query() -> None:
    monitor = _monitor()
    monitor.update(_state(0, contact=False))
    monitor.update(_state(1, contact=True))
    diagnosis = monitor.update(_state(2, contact=False))

    query = phase_query_from_oracle_diagnosis(
        diagnosis,
        visual_embedding=torch.tensor([1.0, 0.0]),
        capability_labels=("stable-contact",),
    )

    assert query.phase_name == "contact"
    assert query.object_labels == ("cup",)
    assert query.action_labels == ("grasp",)
    assert query.failure_types == ("unstable_contact",)
    assert query.capability_labels == ("stable-contact",)


def test_noop_diagnosis_cannot_construct_retrieval_query() -> None:
    diagnosis = _monitor().update(_state(0, contact=False))
    assert not diagnosis.should_adapt

    with pytest.raises(RuntimeError, match="no-op"):
        phase_query_from_oracle_diagnosis(
            diagnosis,
            visual_embedding=[1.0, 0.0],
        )
