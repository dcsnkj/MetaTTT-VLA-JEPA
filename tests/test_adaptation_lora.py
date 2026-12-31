import copy

import pytest
import torch
from torch import nn

from metattt.adaptation import (
    AdapterStateManager,
    LoRALinear,
    PhaseTTTAdapter,
    TTTOptimizerConfig,
    ValidationDecision,
    build_ttt_optimizer,
    inject_lora_adapters,
    run_ttt_steps,
)
from metattt.losses import phase_masked_jepa_l1_loss


class ToyPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(3, 4, bias=False)
        self.vj_predictor = nn.Linear(4, 1, bias=False)
        self.action_head = nn.Linear(4, 2, bias=False)

    def world(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.vj_predictor(torch.tanh(self.shared(inputs)))

    def action(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.action_head(torch.tanh(self.shared(inputs)))


def _setup(lr: float = 0.1, steps: int = 2):
    torch.manual_seed(7)
    model = ToyPolicy()
    manager = inject_lora_adapters(
        model,
        include_patterns=(r"^shared$",),
        rank=2,
        alpha=2,
    )
    config = TTTOptimizerConfig(
        learning_rate=lr,
        max_steps=steps,
        max_grad_norm=1.0,
        drift_weight=0.0,
    )
    optimizer = build_ttt_optimizer(manager, config)
    return model, manager, config, optimizer


def _assert_tensor_state_equal(left, right) -> None:
    assert set(left) == set(right)
    for key in left:
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)


def _assert_nested_equal(left, right) -> None:
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right)
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right):
            _assert_nested_equal(left_item, right_item)
    else:
        assert left == right


def test_injection_freezes_everything_except_explicit_shared_lora() -> None:
    model, manager, _, optimizer = _setup()

    assert isinstance(model.shared, LoRALinear)
    assert isinstance(model.vj_predictor, nn.Linear)
    assert isinstance(model.action_head, nn.Linear)
    assert manager.trainable_parameter_names() == (
        "shared.lora_down.weight",
        "shared.lora_up.weight",
    )
    assert {id(parameter) for group in optimizer.param_groups for parameter in group["params"]} == {
        id(parameter) for parameter in manager.adapter_parameters()
    }
    manager.assert_only_adapters_trainable()


def test_forbidden_predictor_match_is_rejected_even_with_allow_pattern() -> None:
    with pytest.raises(ValueError, match="forbidden"):
        inject_lora_adapters(
            ToyPolicy(),
            include_patterns=(r"^vj_predictor$",),
        )


def test_masked_world_loss_updates_shared_lora_and_changes_action() -> None:
    model, manager, config, optimizer = _setup(steps=3)
    video_tokens = torch.tensor(
        [[[1.0, 0.0, -1.0], [0.5, 1.0, 0.0], [-0.5, 0.5, 1.0]]]
    )
    phase_mask = torch.tensor([[0.0, 1.0, 1.0]])
    target = torch.zeros(1, 3, 1, 1)
    action_input = torch.tensor([[0.2, -0.4, 0.8]])
    action_before = model.action(action_input).detach().clone()
    frozen_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if name not in manager.trainable_parameter_names()
    }
    reference = manager.adapter_state_dict()

    def phase_loss() -> torch.Tensor:
        prediction = model.world(video_tokens).unsqueeze(2)
        return phase_masked_jepa_l1_loss(prediction, target, phase_mask).loss

    summary = run_ttt_steps(
        phase_loss,
        adapters=manager,
        optimizer=optimizer,
        config=config,
        reference_state=reference,
    )

    assert len(summary.steps) == 3
    assert summary.steps[0].gradient_norm > 0
    assert not torch.equal(model.action(action_input).detach(), action_before)
    for name, expected in frozen_before.items():
        torch.testing.assert_close(dict(model.named_parameters())[name], expected, rtol=0, atol=0)


def test_snapshot_rollback_restores_adapter_and_optimizer_exactly() -> None:
    model, manager, config, optimizer = _setup(steps=1)
    state = AdapterStateManager(manager, optimizer)
    state.activate_episode("episode-a")
    state.snapshot()
    inputs = torch.tensor([[1.0, 2.0, 3.0]])

    run_ttt_steps(
        lambda: model.world(inputs).square().mean(),
        adapters=manager,
        optimizer=optimizer,
        config=config,
        reference_state=state.pending_adapter_state(),
    )
    state.commit()
    baseline_adapter = manager.adapter_state_dict()
    baseline_optimizer = copy.deepcopy(optimizer.state_dict())
    assert optimizer.state
    state.snapshot()
    run_ttt_steps(
        lambda: (model.world(inputs) - 2).square().mean(),
        adapters=manager,
        optimizer=optimizer,
        config=config,
        reference_state=state.pending_adapter_state(),
    )
    state.rollback()

    _assert_tensor_state_equal(manager.adapter_state_dict(), baseline_adapter)
    _assert_nested_equal(optimizer.state_dict(), baseline_optimizer)
    assert not state.has_pending_snapshot()


def test_committed_fast_state_is_isolated_between_episodes() -> None:
    model, manager, config, optimizer = _setup(steps=1)
    state = AdapterStateManager(manager, optimizer)
    inputs = torch.tensor([[1.0, 2.0, 3.0]])
    baseline = manager.adapter_state_dict()

    state.activate_episode("episode-a")
    state.snapshot()
    run_ttt_steps(
        lambda: (model.world(inputs) - 1).square().mean(),
        adapters=manager,
        optimizer=optimizer,
        config=config,
        reference_state=state.pending_adapter_state(),
    )
    state.commit()
    episode_a = manager.adapter_state_dict()

    state.activate_episode("episode-b")
    _assert_tensor_state_equal(manager.adapter_state_dict(), baseline)
    state.snapshot()
    run_ttt_steps(
        lambda: (model.world(inputs) + 1).square().mean(),
        adapters=manager,
        optimizer=optimizer,
        config=config,
        reference_state=state.pending_adapter_state(),
    )
    state.commit()
    episode_b = manager.adapter_state_dict()
    assert any(not torch.equal(episode_a[key], episode_b[key]) for key in episode_a)

    state.activate_episode("episode-a")
    _assert_tensor_state_equal(manager.adapter_state_dict(), episode_a)
    state.reset_episode()
    assert state.active_episode_id is None
    _assert_tensor_state_equal(manager.adapter_state_dict(), baseline)


def test_transactional_adapter_rolls_back_rejected_update() -> None:
    model, manager, config, optimizer = _setup(steps=1)
    state = AdapterStateManager(manager, optimizer)
    adapter = PhaseTTTAdapter(manager, optimizer, state, config)
    baseline = manager.adapter_state_dict()
    inputs = torch.tensor([[1.0, 2.0, 3.0]])
    rejection = ValidationDecision(
        accepted=False,
        reasons=("action drift exceeded the limit",),
        phase_improvement=0.2,
        nonphase_degradation=0.0,
        action_drift=0.5,
        score=-0.3,
    )

    outcome = adapter.adapt(
        "episode-a",
        loss_closure=lambda: model.world(inputs).square().mean(),
        validation_closure=lambda: rejection,
    )

    assert not outcome.committed
    assert outcome.rolled_back
    _assert_tensor_state_equal(manager.adapter_state_dict(), baseline)


def test_transactional_adapter_commits_accepted_update() -> None:
    model, manager, config, optimizer = _setup(steps=1)
    state = AdapterStateManager(manager, optimizer)
    adapter = PhaseTTTAdapter(manager, optimizer, state, config)
    baseline = manager.adapter_state_dict()
    inputs = torch.tensor([[1.0, 2.0, 3.0]])
    acceptance = ValidationDecision(
        accepted=True,
        reasons=(),
        phase_improvement=0.2,
        nonphase_degradation=0.0,
        action_drift=0.01,
        score=0.19,
    )

    outcome = adapter.adapt(
        "episode-a",
        loss_closure=lambda: model.world(inputs).square().mean(),
        validation_closure=lambda: acceptance,
    )

    assert outcome.committed
    assert not outcome.rolled_back
    assert any(
        not torch.equal(manager.adapter_state_dict()[key], baseline[key])
        for key in baseline
    )


def test_transactional_adapter_rolls_back_nonfinite_loss() -> None:
    model, manager, config, optimizer = _setup(steps=1)
    state = AdapterStateManager(manager, optimizer)
    adapter = PhaseTTTAdapter(manager, optimizer, state, config)
    baseline = manager.adapter_state_dict()

    outcome = adapter.adapt(
        "episode-a",
        loss_closure=lambda: model.shared.lora_up.weight.sum() * float("nan"),
        validation_closure=lambda: pytest.fail("validation must not run"),
    )

    assert outcome.rolled_back
    assert "NaN or Inf" in outcome.failure_reason
    _assert_tensor_state_equal(manager.adapter_state_dict(), baseline)
