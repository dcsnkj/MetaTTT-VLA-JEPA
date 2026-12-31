from types import SimpleNamespace

import pytest
import torch
from torch import nn

from metattt.adaptation import (
    LoRALinear,
    adapt_vla_jepa_condition_batches,
    adapt_vla_jepa_phase_batch,
    build_nonphase_token_mask,
    build_vla_jepa_ttt_runtime,
    split_phase_token_mask,
)
from metattt.losses import phase_masked_jepa_l1_loss
from metattt.schemas import PhaseTokenBatch


class ToyVLAJEPA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qwen_vl_interface = nn.Module()
        self.qwen_vl_interface.shared_q_proj = nn.Linear(3, 4, bias=False)
        self.vj_encoder = nn.Linear(3, 4, bias=False)
        self.vj_predictor = nn.Linear(4, 1, bias=False)
        self.action_model = nn.Linear(4, 2, bias=False)
        self.register_buffer(
            "phase_inputs", torch.tensor([0.7, -0.2, 1.0]).repeat(1, 4, 1)
        )

    def forward(
        self,
        batch: PhaseTokenBatch,
        *,
        phase_token_mask=None,
        retrieval_weight=None,
    ):
        mask = batch.phase_token_mask if phase_token_mask is None else phase_token_mask
        prediction = self.vj_predictor(
            torch.tanh(self.qwen_vl_interface.shared_q_proj(self.phase_inputs))
        ).unsqueeze(2)
        target = torch.ones_like(prediction)
        loss = phase_masked_jepa_l1_loss(
            prediction,
            target,
            mask,
            retrieval_weight=retrieval_weight,
        ).loss
        return {"wm_loss": loss}

    def action(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(self.qwen_vl_interface.shared_q_proj(inputs))
        return self.action_model(hidden)


def _config(include_patterns=None):
    adaptation = SimpleNamespace(
        include_patterns=include_patterns
        or (r"^qwen_vl_interface\.shared_q_proj$",),
        rank=2,
        alpha=4,
        dropout=0.0,
        learning_rate=2e-4,
        max_steps=2,
        max_grad_norm=0.5,
        weight_decay=0.0,
        drift_weight=0.01,
    )
    validation = SimpleNamespace(
        min_phase_improvement=0.01,
        max_nonphase_degradation=0.03,
        max_action_drift=0.2,
        score_threshold=None,
        nonphase_penalty=2.0,
        action_penalty=3.0,
    )
    return SimpleNamespace(
        metattt=SimpleNamespace(adaptation=adaptation, validation=validation)
    )


def test_runtime_builds_independent_optimizer_from_config() -> None:
    model = ToyVLAJEPA()

    runtime = build_vla_jepa_ttt_runtime(model, _config())

    assert isinstance(model.qwen_vl_interface.shared_q_proj, LoRALinear)
    assert runtime.optimizer_config.learning_rate == pytest.approx(2e-4)
    assert runtime.optimizer_config.max_steps == 2
    assert runtime.validation_config.action_penalty == pytest.approx(3.0)
    assert runtime.state.optimizer is runtime.optimizer
    assert runtime.engine.optimizer is runtime.optimizer
    runtime.adapters.assert_only_adapters_trainable()


def test_runtime_cannot_override_builtin_predictor_deny_list() -> None:
    with pytest.raises(ValueError, match="forbidden"):
        build_vla_jepa_ttt_runtime(
            ToyVLAJEPA(),
            _config(include_patterns=(r"^vj_predictor$",)),
        )


def test_phase_split_preserves_soft_mass_without_overlap() -> None:
    source = torch.tensor(
        [[0.0, 1.0, 0.5, 1.0, 0.0], [0.0, 0.2, 0.8, 1.0, 0.0]]
    )

    split = split_phase_token_mask(
        source, validation_fraction=0.34, strategy="tail"
    )

    torch.testing.assert_close(split.train_mask + split.held_out_mask, source)
    assert not ((split.train_mask > 0) & (split.held_out_mask > 0)).any()
    torch.testing.assert_close(
        split.train_mask,
        torch.tensor(
            [[0.0, 1.0, 0.5, 0.0, 0.0], [0.0, 0.2, 0.8, 0.0, 0.0]]
        ),
    )
    torch.testing.assert_close(
        split.held_out_mask,
        torch.tensor(
            [[0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]]
        ),
    )


def test_uniform_phase_split_is_deterministic() -> None:
    source = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])

    first = split_phase_token_mask(
        source, validation_fraction=0.5, strategy="uniform"
    )
    second = split_phase_token_mask(
        source, validation_fraction=0.5, strategy="uniform"
    )

    torch.testing.assert_close(first.train_mask, second.train_mask)
    torch.testing.assert_close(first.held_out_mask, second.held_out_mask)
    assert first.held_out_mask.tolist() == [[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]]


def test_phase_split_refuses_single_token_validation_leakage() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        split_phase_token_mask(torch.tensor([[0.0, 1.0, 0.0]]))


def test_nonphase_mask_excludes_soft_boundary_positions() -> None:
    mask = build_nonphase_token_mask(torch.tensor([[0.0, 0.2, 1.0, 0.0]]))

    assert mask.tolist() == [[1.0, 0.0, 0.0, 1.0]]


def test_phase_batch_runtime_connects_update_validation_and_action_path() -> None:
    torch.manual_seed(11)
    model = ToyVLAJEPA()
    config = _config()
    config.metattt.adaptation.learning_rate = 0.05
    config.metattt.adaptation.max_steps = 3
    config.metattt.validation.min_phase_improvement = 0.0
    config.metattt.validation.max_action_drift = 1.0
    config.metattt.validation.action_penalty = 0.0
    runtime = build_vla_jepa_ttt_runtime(model, config)
    batch = PhaseTokenBatch(
        video=torch.zeros(1, 2, 8, 3, 2, 2, dtype=torch.uint8),
        phase_token_mask=torch.tensor([[1.0, 1.0, 1.0, 0.0]]),
        retrieval_weight=torch.ones(1),
        lang=("grasp the cup",),
        video_id=("cup-contact",),
    )
    action_input = torch.tensor([[0.2, -0.4, 0.8]])
    action_before = model.action(action_input).detach().clone()
    action_head_before = model.action_model.weight.detach().clone()

    result = adapt_vla_jepa_phase_batch(
        runtime,
        model,
        batch,
        episode_id="episode-contact",
        action_closure=lambda: model.action(action_input),
    )

    assert result.transaction.committed
    assert result.transaction.validation is not None
    assert result.transaction.validation.phase_improvement > 0
    assert not torch.equal(model.action(action_input).detach(), action_before)
    torch.testing.assert_close(model.action_model.weight, action_head_before, rtol=0, atol=0)
    assert not (
        (result.phase_split.train_mask > 0)
        & (result.phase_split.held_out_mask > 0)
    ).any()


def test_condition_runtime_uses_disjoint_held_out_videos() -> None:
    torch.manual_seed(13)
    model = ToyVLAJEPA()
    config = _config()
    config.metattt.adaptation.learning_rate = 0.05
    config.metattt.adaptation.max_steps = 2
    config.metattt.validation.min_phase_improvement = 0.0
    config.metattt.validation.max_action_drift = 1.0
    config.metattt.validation.action_penalty = 0.0
    runtime = build_vla_jepa_ttt_runtime(model, config)
    train = PhaseTokenBatch(
        video=torch.zeros(1, 2, 8, 3, 2, 2, dtype=torch.uint8),
        phase_token_mask=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        retrieval_weight=torch.ones(1),
        lang=("grasp the cup",),
        video_id=("training-video",),
    )
    validation = PhaseTokenBatch(
        video=torch.zeros(1, 2, 8, 3, 2, 2, dtype=torch.uint8),
        phase_token_mask=torch.tensor([[0.0, 1.0, 0.0, 0.0]]),
        retrieval_weight=torch.ones(1),
        lang=("grasp the cup",),
        video_id=("held-out-video",),
    )
    action_input = torch.tensor([[0.2, -0.4, 0.8]])

    result = adapt_vla_jepa_condition_batches(
        runtime,
        model,
        train,
        validation,
        episode_id="episode-held-out-video",
        action_closure=lambda: model.action(action_input),
    )

    assert result.transaction.committed
    assert result.transaction.validation is not None
    assert result.transaction.validation.phase_improvement > 0
    assert result.validation_nonphase_mask.tolist() == [[1.0, 0.0, 1.0, 1.0]]


def test_condition_runtime_rejects_train_validation_video_overlap() -> None:
    model = ToyVLAJEPA()
    runtime = build_vla_jepa_ttt_runtime(model, _config())
    batch = PhaseTokenBatch(
        video=torch.zeros(1, 2, 8, 3, 2, 2, dtype=torch.uint8),
        phase_token_mask=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        retrieval_weight=torch.ones(1),
        lang=("grasp the cup",),
        video_id=("same-video",),
    )

    with pytest.raises(ValueError, match="disjoint source videos"):
        adapt_vla_jepa_condition_batches(
            runtime,
            model,
            batch,
            batch,
            episode_id="episode-leak",
            action_closure=lambda: model.action(torch.ones(1, 3)),
        )
