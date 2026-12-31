from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from metattt.backbones import (
    phase_token_batch_to_vla_examples,
    resolve_video_cot_prompt,
    vla_jepa_phase_loss_from_flat_tokens,
    vla_jepa_world_loss_from_flat_tokens,
)
from metattt.schemas import PhaseTokenBatch


def test_video_prompt_falls_back_for_published_task_checkpoint_config() -> None:
    config = SimpleNamespace(datasets=SimpleNamespace(vla_data=SimpleNamespace()))

    prompt = resolve_video_cot_prompt(config)

    assert "{instruction}" in prompt
    assert "{actions}" in prompt


def test_video_prompt_preserves_explicit_pretraining_config() -> None:
    config = {
        "datasets": {"video_data": {"CoT_prompt": "Observe {instruction}: {actions}"}}
    }

    assert resolve_video_cot_prompt(config) == "Observe {instruction}: {actions}"


def test_adapter_all_ones_matches_upstream_flat_l1() -> None:
    generator = torch.Generator().manual_seed(13)
    prediction = torch.randn(2, 12, 4, generator=generator)
    target = torch.randn(2, 12, 4, generator=generator)

    output = vla_jepa_phase_loss_from_flat_tokens(
        prediction,
        target,
        torch.ones(2, 3),
        target_temporal_steps=3,
    )

    torch.testing.assert_close(output.loss, F.l1_loss(prediction, target))


def test_adapter_applies_mask_to_target_temporal_axis() -> None:
    prediction = torch.zeros(1, 6, 1, requires_grad=True)
    target = torch.ones_like(prediction)

    output = vla_jepa_phase_loss_from_flat_tokens(
        prediction,
        target,
        torch.tensor([[0.0, 1.0, 0.0]]),
        target_temporal_steps=3,
    )
    output.loss.backward()

    gradient = prediction.grad.reshape(1, 3, 2, 1)
    torch.testing.assert_close(gradient[:, 0], torch.zeros_like(gradient[:, 0]))
    assert gradient[:, 1].abs().sum() > 0
    torch.testing.assert_close(gradient[:, 2], torch.zeros_like(gradient[:, 2]))


def test_adapter_rejects_ambiguous_flat_shape() -> None:
    with pytest.raises(ValueError, match="cannot be divided"):
        vla_jepa_phase_loss_from_flat_tokens(
            torch.zeros(1, 5, 2),
            torch.zeros(1, 5, 2),
            torch.ones(1, 2),
            target_temporal_steps=2,
        )


def test_adapter_requires_target_time_mask_not_full_context_time() -> None:
    with pytest.raises(ValueError, match="target-time shape"):
        vla_jepa_phase_loss_from_flat_tokens(
            torch.zeros(1, 6, 2),
            torch.zeros(1, 6, 2),
            torch.ones(1, 4),
            target_temporal_steps=3,
        )


def test_world_loss_without_mask_uses_exact_upstream_full_l1() -> None:
    generator = torch.Generator().manual_seed(31)
    prediction = torch.randn(2, 6, 4, generator=generator)
    target = torch.randn(2, 6, 4, generator=generator)

    loss, diagnostics = vla_jepa_world_loss_from_flat_tokens(
        prediction,
        target,
        None,
        target_temporal_steps=3,
    )

    assert torch.equal(loss, F.l1_loss(prediction, target))
    assert diagnostics is None


def test_world_loss_returns_phase_diagnostics_outside_optimization_loss() -> None:
    prediction = torch.zeros(1, 4, 1)
    target = torch.tensor([[[2.0], [2.0], [8.0], [8.0]]])

    loss, diagnostics = vla_jepa_world_loss_from_flat_tokens(
        prediction,
        target,
        torch.tensor([[1.0, 0.0]]),
        target_temporal_steps=2,
    )

    assert diagnostics is not None
    torch.testing.assert_close(loss, torch.tensor(2.0))
    torch.testing.assert_close(diagnostics.full_loss, torch.tensor(5.0))


def test_phase_batch_bridge_uses_video_only_examples_and_preserves_mask() -> None:
    batch = PhaseTokenBatch(
        video=torch.zeros(2, 2, 8, 3, 4, 5, dtype=torch.uint8),
        phase_token_mask=torch.tensor([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0]]),
        retrieval_weight=torch.ones(2),
        lang=("grasp cup", "grasp mug"),
        video_id=("v1", "v2"),
    )

    examples = phase_token_batch_to_vla_examples(batch)

    assert len(examples) == 2
    assert examples[0]["video"].shape == (2, 8, 4, 5, 3)
    assert examples[0]["image"][0].size == (5, 4)
    assert "action" not in examples[0]
    assert "state" not in examples[0]
    torch.testing.assert_close(examples[1]["phase_token_mask"], batch.phase_token_mask[1])
