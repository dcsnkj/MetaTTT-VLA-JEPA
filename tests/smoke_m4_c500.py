"""C500 smoke test for oracle diagnosis -> FailureContext gating."""

from __future__ import annotations

import json

import torch

from metattt.diagnostics import OracleObservation, OraclePhaseMonitor


def observation(step: int, *, contact: bool, failure: bool = False) -> OracleObservation:
    return OracleObservation(
        episode_id="m4-smoke",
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


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("MetaX C500 is required for this smoke test")
    monitor = OraclePhaseMonitor(
        episode_id="m4-smoke",
        instruction="grasp the cup",
    )
    monitor.update(observation(0, contact=False))
    monitor.update(observation(1, contact=True))
    diagnosis = monitor.update(observation(2, contact=False, failure=True))
    context = diagnosis.to_failure_context()

    distribution = context.phase_distribution.to("cuda")
    if diagnosis.retrieval_phases != ("contact",):
        raise AssertionError("contact failure escaped the strict contact-only gate")
    if not torch.isclose(distribution.sum(), torch.ones((), device="cuda")):
        raise AssertionError("phase distribution is not normalized")

    print(
        json.dumps(
            {
                "device": str(distribution.device),
                "phase": diagnosis.phase_name,
                "retrieval_phases": diagnosis.retrieval_phases,
                "confidence": diagnosis.confidence,
                "risk_score": diagnosis.risk_score,
                "failure_type": diagnosis.failure_type,
                "should_adapt": diagnosis.should_adapt,
                "contact_event": {
                    "start": monitor.contact_events[-1].start_step,
                    "end": monitor.contact_events[-1].end_step,
                    "reason": monitor.contact_events[-1].end_reason,
                },
                "history_shape": list(context.recent_observations.shape),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
