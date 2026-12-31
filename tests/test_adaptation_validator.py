import pytest
import torch

from metattt.adaptation import (
    ValidationConfig,
    evaluate_adaptation,
    require_disjoint_token_masks,
)


def test_disjoint_train_and_held_out_masks_are_required() -> None:
    require_disjoint_token_masks(
        torch.tensor([[1.0, 0.0, 0.0]]),
        torch.tensor([[0.0, 1.0, 0.0]]),
    )

    with pytest.raises(ValueError, match="overlap"):
        require_disjoint_token_masks(
            torch.tensor([[0.5, 0.0, 0.0]]),
            torch.tensor([[0.1, 0.9, 0.0]]),
        )


def test_validation_accepts_only_jointly_safe_improvement() -> None:
    decision = evaluate_adaptation(
        baseline_phase_loss=1.0,
        adapted_phase_loss=0.8,
        baseline_nonphase_loss=0.5,
        adapted_nonphase_loss=0.51,
        baseline_action=torch.zeros(2, 3),
        adapted_action=torch.full((2, 3), 0.02),
        config=ValidationConfig(max_nonphase_degradation=0.02, max_action_drift=0.1),
    )

    assert decision.accepted
    assert decision.phase_improvement == pytest.approx(0.2)
    assert decision.nonphase_degradation == pytest.approx(0.01)
    assert decision.action_drift == pytest.approx(0.02)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"adapted_phase_loss": 1.0}, "phase loss"),
        ({"adapted_nonphase_loss": 0.6}, "nonphase"),
        ({"adapted_action": torch.ones(2, 3)}, "action drift"),
        ({"safety_violations": 1}, "safety constraints"),
        ({"gradients_finite": False}, "gradients"),
        ({"parameters_finite": False}, "parameters"),
    ],
)
def test_each_safety_gate_rejects(overrides, reason) -> None:
    arguments = {
        "baseline_phase_loss": 1.0,
        "adapted_phase_loss": 0.5,
        "baseline_nonphase_loss": 0.5,
        "adapted_nonphase_loss": 0.5,
        "baseline_action": torch.zeros(2, 3),
        "adapted_action": torch.zeros(2, 3),
    }
    arguments.update(overrides)

    decision = evaluate_adaptation(**arguments)

    assert not decision.accepted
    assert any(reason in item for item in decision.reasons)
