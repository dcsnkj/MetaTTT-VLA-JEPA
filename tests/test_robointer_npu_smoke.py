import copy
import pytest
from metattt.scripts.smoke_robointer_npu import validate_smoke_transaction


def transaction(accepted=True):
    return {
        "committed": accepted, "rolled_back": not accepted,
        "step_summary": {"steps": [
            {"step": i, "task_loss": 1.0, "drift_loss": 0.0, "total_loss": 1.0, "gradient_norm": 0.1}
            for i in range(1, 4)
        ]},
        "validation": {"accepted": accepted, "phase_improvement": 0.1,
                       "nonphase_degradation": 0.0, "action_drift": 0.01, "score": 0.09},
        "failure_reason": None if accepted else "action drift limit exceeded",
    }


@pytest.mark.parametrize("accepted", [True, False])
def test_complete_finite_validation_accepts_commit_or_safe_rollback(accepted):
    validate_smoke_transaction(transaction(accepted), 3)


def test_numerical_abort_is_not_a_successful_smoke():
    value = transaction(False)
    value.update(step_summary=None, validation=None, failure_reason="TTT loss is NaN")
    with pytest.raises(RuntimeError, match="step budget"):
        validate_smoke_transaction(value, 3)


@pytest.mark.parametrize("mutation,match", [
    (lambda t: t["step_summary"]["steps"].pop(), "step budget"),
    (lambda t: t["step_summary"]["steps"][1].update(step=4), "consecutive"),
    (lambda t: t["step_summary"]["steps"][0].update(total_loss=float("nan")), "non-finite"),
    (lambda t: [s.update(gradient_norm=0.0) for s in t["step_summary"]["steps"]], "non-zero"),
    (lambda t: t.update(validation=None), "not performed"),
    (lambda t: t["validation"].update(action_drift=float("inf")), "non-finite"),
    (lambda t: t.update(rolled_back=True), "xor"),
    (lambda t: t["validation"].update(accepted=False), "disagrees"),
])
def test_invalid_smoke_evidence_is_rejected(mutation, match):
    value = copy.deepcopy(transaction())
    mutation(value)
    with pytest.raises(RuntimeError, match=match):
        validate_smoke_transaction(value, 3)


@pytest.mark.parametrize("override,expected", [(None, 0.1), (0.1, 0.1), (0.05, 0.05), (0.0, 0.0)])
def test_drift_probe_can_only_preserve_or_tighten_the_gate(override, expected):
    from metattt.scripts.smoke_robointer_npu import resolve_action_drift_limit
    assert resolve_action_drift_limit(0.1, override) == expected


@pytest.mark.parametrize("override", [-0.1, 0.2, float("nan"), float("inf")])
def test_drift_probe_never_relaxes_or_invalidates_the_gate(override):
    from metattt.scripts.smoke_robointer_npu import resolve_action_drift_limit
    with pytest.raises(ValueError):
        resolve_action_drift_limit(0.1, override)
