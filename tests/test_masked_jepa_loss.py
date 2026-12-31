import pytest
import torch
from torch.nn import functional as F

from metattt.losses import phase_masked_jepa_l1_loss


def test_all_ones_mask_matches_full_mean_l1() -> None:
    generator = torch.Generator().manual_seed(7)
    prediction = torch.randn(3, 4, 2, 5, generator=generator)
    target = torch.randn(3, 4, 2, 5, generator=generator)

    output = phase_masked_jepa_l1_loss(prediction, target, torch.ones(3, 4))

    torch.testing.assert_close(output.loss, F.l1_loss(prediction, target))
    torch.testing.assert_close(output.loss, output.full_loss)


def test_non_target_tokens_have_zero_gradient_and_target_is_stopped() -> None:
    prediction = torch.zeros(1, 4, 2, 3, requires_grad=True)
    target = torch.ones_like(prediction, requires_grad=True)
    mask = torch.tensor([[0.0, 1.0, 0.0, 1.0]])

    output = phase_masked_jepa_l1_loss(prediction, target, mask)
    output.loss.backward()

    assert prediction.grad is not None
    torch.testing.assert_close(prediction.grad[:, 0], torch.zeros_like(prediction.grad[:, 0]))
    torch.testing.assert_close(prediction.grad[:, 2], torch.zeros_like(prediction.grad[:, 2]))
    assert prediction.grad[:, 1].abs().sum() > 0
    assert prediction.grad[:, 3].abs().sum() > 0
    assert target.grad is None


def test_each_video_is_normalized_before_batch_aggregation() -> None:
    prediction = torch.zeros(2, 4, 1, 1)
    target = torch.zeros_like(prediction)
    target[0, 0] = 2.0
    target[1, :3] = 4.0
    mask = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]])

    output = phase_masked_jepa_l1_loss(prediction, target, mask)

    torch.testing.assert_close(output.phase_loss_per_video, torch.tensor([2.0, 4.0]))
    torch.testing.assert_close(output.loss, torch.tensor(3.0))
    torch.testing.assert_close(output.normalized_video_weight, torch.tensor([0.5, 0.5]))


def test_soft_mask_weights_temporal_steps() -> None:
    prediction = torch.zeros(1, 2, 1, 1)
    target = torch.tensor([[[[2.0]], [[6.0]]]])
    mask = torch.tensor([[1.0, 0.5]])

    output = phase_masked_jepa_l1_loss(prediction, target, mask)

    expected = torch.tensor((2.0 + 0.5 * 6.0) / 1.5)
    torch.testing.assert_close(output.loss, expected)


def test_retrieval_weights_are_normalized_over_videos() -> None:
    prediction = torch.zeros(2, 1, 1, 1)
    target = torch.tensor([[[[1.0]]], [[[5.0]]]])

    output = phase_masked_jepa_l1_loss(
        prediction,
        target,
        torch.ones(2, 1),
        retrieval_weight=torch.tensor([3.0, 1.0]),
    )

    torch.testing.assert_close(output.normalized_video_weight, torch.tensor([0.75, 0.25]))
    torch.testing.assert_close(output.loss, torch.tensor(2.0))


def test_empty_mask_errors_by_default() -> None:
    with pytest.raises(ValueError, match=r"batch indices \[1\]"):
        phase_masked_jepa_l1_loss(
            torch.zeros(2, 2, 1, 1),
            torch.ones(2, 2, 1, 1),
            torch.tensor([[1.0, 0.0], [0.0, 0.0]]),
        )


def test_empty_mask_can_be_ignored_without_diluting_valid_video() -> None:
    output = phase_masked_jepa_l1_loss(
        torch.zeros(2, 2, 1, 1),
        torch.tensor([[[[3.0]], [[9.0]]], [[[100.0]], [[100.0]]]]),
        torch.tensor([[1.0, 0.0], [0.0, 0.0]]),
        empty_mask="ignore",
    )

    torch.testing.assert_close(output.loss, torch.tensor(3.0))
    torch.testing.assert_close(output.normalized_video_weight, torch.tensor([1.0, 0.0]))
    assert output.valid_video_mask.tolist() == [True, False]


def test_shape_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="phase_token_mask"):
        phase_masked_jepa_l1_loss(
            torch.zeros(1, 2, 3, 4),
            torch.zeros(1, 2, 3, 4),
            torch.ones(1, 3),
        )
