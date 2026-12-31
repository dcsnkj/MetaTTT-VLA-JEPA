import pytest
import torch

from metattt.localization import frame_mask_to_token_mask


def test_mean_preserves_soft_boundary_mass() -> None:
    frame_mask = torch.tensor([[0.0, 1.0, 1.0, 0.0]])

    token_mask = frame_mask_to_token_mask(frame_mask, tubelet_size=2)

    torch.testing.assert_close(token_mask, torch.tensor([[0.5, 0.5]]))


def test_any_and_all_reductions_are_explicit() -> None:
    frame_mask = torch.tensor([0.0, 1.0, 1.0, 1.0])

    any_mask = frame_mask_to_token_mask(frame_mask, 2, reduction="any")
    all_mask = frame_mask_to_token_mask(frame_mask, 2, reduction="all")

    torch.testing.assert_close(any_mask, torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(all_mask, torch.tensor([0.0, 1.0]))


def test_strict_mode_rejects_partial_tubelet() -> None:
    with pytest.raises(ValueError, match="not divisible"):
        frame_mask_to_token_mask(torch.ones(5), tubelet_size=2)


def test_non_strict_mode_zero_pads_partial_tubelet() -> None:
    token_mask = frame_mask_to_token_mask(
        torch.tensor([1.0, 1.0, 1.0]), tubelet_size=2, strict=False
    )

    torch.testing.assert_close(token_mask, torch.tensor([1.0, 0.5]))


@pytest.mark.parametrize("bad_value", [-0.1, 1.1, float("nan")])
def test_invalid_frame_weights_are_rejected(bad_value: float) -> None:
    frame_mask = torch.tensor([0.0, bad_value])
    with pytest.raises(ValueError):
        frame_mask_to_token_mask(frame_mask, tubelet_size=1)
