"""Real-bank pixels through the full MetaTTT transaction on a small local model.

This is the strongest check that runs without the C500 weights: it decodes real
primary/wrist MP4 frames from the committed RoboInter contact bank, builds the
real ``PhaseTokenBatch``, and drives the production adaptation stack
(``build_vla_jepa_ttt_runtime`` -> ``adapt_vla_jepa_condition_batches``) with a
tiny trainable stand-in for the VLA-JEPA world model.  It therefore verifies the
data -> mask -> masked-loss -> LoRA update -> held-out validation -> commit /
rollback chain, while making no claim about the real backbone.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from metattt.adaptation import (
    build_vla_jepa_ttt_runtime,
    adapt_vla_jepa_condition_batches,
)
from metattt.backbones.vla_jepa import (
    phase_token_batch_to_vla_examples,
    vla_jepa_world_loss_from_flat_tokens,
)
from metattt.data import (
    PhaseVideoCollator,
    build_phase_bank_decoder,
    load_phase_selections,
)
from metattt.data.phase_window import PhaseWindowConfig
from metattt.memory import PhaseManifest
from metattt.schemas import PhaseTokenBatch

REPO_ROOT = Path(__file__).resolve().parents[1]
BANK_DIR = REPO_ROOT / "robointer_contact_bank"
TRAIN_SELECTIONS = BANK_DIR / "related_train_selections.json"
HELD_OUT_SELECTIONS = BANK_DIR / "related_heldout_selections.json"

pytestmark = pytest.mark.skipif(
    not (BANK_DIR / "rh20t_contact_phase_manifest.json").is_file()
    or not TRAIN_SELECTIONS.is_file(),
    reason="committed RoboInter contact bank is unavailable",
)

NUM_TRAIN_VIDEOS = 4
NUM_HELD_OUT_VIDEOS = 2


class _ContactWorldModel(nn.Module):
    """Minimal video-only world model with an injectable shared projection."""

    def __init__(self, hidden: int = 6, obs_dim: int = 3) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.qwen_vl_interface = nn.Module()
        self.qwen_vl_interface.shared_q_proj = nn.Linear(3, hidden, bias=True)
        with torch.no_grad():
            self.qwen_vl_interface.shared_q_proj.weight.zero_()
            self.qwen_vl_interface.shared_q_proj.bias.zero_()
        self.vj_predictor = nn.Linear(hidden, 4, bias=True)
        self.action_model = nn.Linear(hidden, 2, bias=True)
        self.register_buffer("target_decoder", torch.randn(3, 4, generator=generator))
        self.register_buffer("observation", torch.rand(1, obs_dim, generator=generator))

    def _tokens(self, batch: PhaseTokenBatch) -> torch.Tensor:
        video = batch.video.to(dtype=torch.float32) / 255.0
        frames = video.mean(dim=(1, 4, 5))  # [B, T, C] over views, height, width
        return frames[:, :3]  # first three kept temporal steps

    def _prediction(self, batch: PhaseTokenBatch) -> torch.Tensor:
        hidden = self.qwen_vl_interface.shared_q_proj(self._tokens(batch))
        return self.vj_predictor(hidden).unsqueeze(2)

    def forward(self, batch, *, phase_token_mask=None, retrieval_weight=None):
        from metattt.losses import phase_masked_jepa_l1_loss

        mask = batch.phase_token_mask if phase_token_mask is None else phase_token_mask
        prediction = self._prediction(batch)
        with torch.no_grad():
            target = (torch.tanh(3.0 * self._tokens(batch)) @ self.target_decoder).unsqueeze(2)
        loss = phase_masked_jepa_l1_loss(
            prediction,
            target,
            mask,
            retrieval_weight=retrieval_weight,
        ).loss
        return {"wm_loss": loss}

    def action(self) -> torch.Tensor:
        hidden = self.qwen_vl_interface.shared_q_proj(self.observation)
        return self.action_model(hidden)


def _config(*, max_action_drift: float) -> SimpleNamespace:
    adaptation = SimpleNamespace(
        include_patterns=(r"^qwen_vl_interface\.shared_q_proj$",),
        rank=2,
        alpha=4.0,
        dropout=0.0,
        learning_rate=0.2,
        max_steps=5,
        max_grad_norm=10.0,
        weight_decay=0.0,
        drift_weight=0.0,
    )
    validation = SimpleNamespace(
        min_phase_improvement=0.0,
        max_nonphase_degradation=0.05,
        max_action_drift=max_action_drift,
        score_threshold=None,
        nonphase_penalty=1.0,
        action_penalty=1.0,
        held_out_fraction=0.25,
        phase_split_strategy="uniform",
        min_train_positions=1,
        min_validation_positions=1,
    )
    return SimpleNamespace(
        metattt=SimpleNamespace(adaptation=adaptation, validation=validation)
    )


def _batches() -> tuple[PhaseTokenBatch, PhaseTokenBatch]:
    manifest = PhaseManifest.load(BANK_DIR / "rh20t_contact_phase_manifest.json")
    decoder = build_phase_bank_decoder(manifest, output_size=(64, 64), video_root=BANK_DIR)
    collator = PhaseVideoCollator(
        tubelet_size=2,
        reduction="mean",
        strict_tubelets=True,
        drop_first_encoded_step=True,
        retrieval_weight_mode="uniform",
        empty_target="error",
    )
    window = PhaseWindowConfig(
        num_frames=8,
        pre_context_frames=3,
        post_context_frames=2,
        mask_mode="hard",
        short_video_policy="error",
    )
    from metattt.data import PhaseVideoDataset

    train = PhaseVideoDataset(
        manifest,
        load_phase_selections(TRAIN_SELECTIONS)[:NUM_TRAIN_VIDEOS],
        decoder,
        window,
    )
    held_out = PhaseVideoDataset(
        manifest,
        load_phase_selections(HELD_OUT_SELECTIONS)[:NUM_HELD_OUT_VIDEOS],
        decoder,
        window,
    )
    return collator(list(train)), collator(list(held_out))


def _changed_parameter_names(before: dict[str, torch.Tensor], model: nn.Module) -> set[str]:
    changed = set()
    for name, parameter in model.named_parameters():
        if not torch.equal(before[name], parameter.detach()):
            changed.add(name)
    return changed


def test_real_bank_batch_trains_lora_on_contact_tokens_and_commits() -> None:
    train_batch, held_out_batch = _batches()
    assert train_batch.video.shape == (NUM_TRAIN_VIDEOS, 2, 8, 3, 64, 64)
    assert torch.allclose(
        train_batch.phase_token_mask.sum(dim=1),
        torch.full((NUM_TRAIN_VIDEOS,), 1.5),
    )
    assert not (set(train_batch.video_id) & set(held_out_batch.video_id))

    model = _ContactWorldModel()
    runtime = build_vla_jepa_ttt_runtime(model, _config(max_action_drift=100.0))
    before = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    baseline_action = model.action().detach().clone()

    result = adapt_vla_jepa_condition_batches(
        runtime,
        model,
        train_batch,
        held_out_batch,
        episode_id="robointer-bank-smoke",
        action_closure=lambda: model.action(),
    )

    assert result.transaction.committed is True
    assert result.transaction.rolled_back is False
    summary = result.transaction.step_summary
    assert summary is not None
    assert len(summary.steps) == 5
    assert all(
        float(step.gradient_norm) > 0 for step in summary.steps
    ), [float(step.gradient_norm) for step in summary.steps]
    assert all(
        torch.isfinite(torch.tensor(float(step.task_loss))) for step in summary.steps
    )

    changed = _changed_parameter_names(before, model)
    assert changed, "LoRA update did not change any parameter"
    assert all("qwen_vl_interface.shared_q_proj" in name for name in changed), changed
    assert all("lora" in name for name in changed), changed

    # The masked world loss must move the *action* path, not only the predictor.
    adapted_action = model.action().detach()
    drift = float((adapted_action - baseline_action).square().mean().sqrt())
    assert drift > 0, "adaptation did not change the action output"

    decision = result.transaction.validation
    assert decision is not None
    assert decision.accepted is True
    assert decision.phase_improvement > 0
    assert result.baseline_phase_loss > 0


def test_real_bank_batch_rolls_back_when_action_drift_exceeds_limit() -> None:
    train_batch, held_out_batch = _batches()
    model = _ContactWorldModel()
    runtime = build_vla_jepa_ttt_runtime(model, _config(max_action_drift=1e-12))
    before = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }

    result = adapt_vla_jepa_condition_batches(
        runtime,
        model,
        train_batch,
        held_out_batch,
        episode_id="robointer-bank-rollback",
        action_closure=lambda: model.action(),
    )

    assert result.transaction.committed is False
    assert result.transaction.rolled_back is True
    assert result.transaction.validation is not None
    assert "action drift" in " ".join(result.transaction.validation.reasons)
    for name, parameter in model.named_parameters():
        assert torch.equal(before[name], parameter.detach()), name
    assert runtime.state.has_pending_snapshot() is False


def test_real_bank_batch_satisfies_the_vla_jepa_flat_token_contract() -> None:
    """Replicate ``VLA_JEPA.forward``'s tensor algebra on the real bank batch.

    The upstream forward derives ``num_temporal_steps = T // tubelet_size`` and
    hands the predictor ``target_temporal_steps = num_temporal_steps - 1`` flat
    tokens per video.  That is exactly the length of the mask this loader
    produces after dropping the first encoded step, so the two halves of the
    pipeline can only line up when those numbers agree.
    """

    train_batch, _ = _batches()
    examples = phase_token_batch_to_vla_examples(train_batch)

    assert len(examples) == NUM_TRAIN_VIDEOS
    video = examples[0]["video"]
    assert isinstance(video, np.ndarray)
    assert video.dtype == np.uint8
    assert video.shape == (2, 8, 64, 64, 3), video.shape  # upstream wants [V, T, H, W, C]
    # Exactly the stack + transpose the upstream forward performs.
    stacked = np.stack([example["video"] for example in examples])  # [B, V, T, H, W, C]
    assert stacked.transpose(0, 1, 2, 5, 3, 4).shape == (4, 2, 8, 3, 64, 64)
    assert examples[0]["lang"] == train_batch.lang[0]
    assert "action" not in examples[0] and "state" not in examples[0]

    # Upstream algebra: 8 raw frames, tubelet 2 -> 4 encoded steps -> 3 targets.
    tubelet_size = 2
    num_temporal_steps = 8 // tubelet_size
    target_temporal_steps = num_temporal_steps - 1
    assert train_batch.phase_token_mask.shape == (NUM_TRAIN_VIDEOS, target_temporal_steps)

    # V-JEPA2 ViT-L (facebook/vjepa2-vitl-fpc64-256) uses patch 16 and a 256
    # crop, so one encoded step is 16x16 = 256 spatial tokens with dim 1024.
    # These numbers were confirmed by a real-weight encoder forward on the
    # C500 copies of the checkpoint (see the local audit report).
    tokens_per_step = 16 * 16
    embed_dim = 1024
    prediction = torch.randn(
        NUM_TRAIN_VIDEOS,
        target_temporal_steps * tokens_per_step,
        2 * embed_dim,
        requires_grad=True,
    )
    target = torch.randn_like(prediction)

    loss, diagnostics = vla_jepa_world_loss_from_flat_tokens(
        prediction,
        target,
        train_batch.phase_token_mask,
        target_temporal_steps=target_temporal_steps,
        retrieval_weight=train_batch.retrieval_weight,
    )

    assert loss.ndim == 0
    assert diagnostics is not None
    assert torch.allclose(
        diagnostics.selected_temporal_mass, torch.full((NUM_TRAIN_VIDEOS,), 1.5)
    ), diagnostics.selected_temporal_mass
    assert torch.allclose(
        diagnostics.normalized_video_weight,
        torch.full((NUM_TRAIN_VIDEOS,), 1.0 / NUM_TRAIN_VIDEOS),
    )
    loss.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()
    # Only the two contact-bearing target steps may receive gradient.
    active = (train_batch.phase_token_mask > 0)
    assert active.sum().item() == 2 * NUM_TRAIN_VIDEOS

    # A mask whose length disagrees with the upstream target-step count must fail.
    with pytest.raises(ValueError, match="target-time shape"):
        vla_jepa_world_loss_from_flat_tokens(
            prediction,
            target,
            train_batch.phase_token_mask[:, :2],
            target_temporal_steps=target_temporal_steps,
        )
    # An all-context mask must fail rather than silently train on nothing.
    with pytest.raises(ValueError, match="empty"):
        vla_jepa_world_loss_from_flat_tokens(
            prediction,
            target,
            torch.zeros_like(train_batch.phase_token_mask),
            target_temporal_steps=target_temporal_steps,
        )
