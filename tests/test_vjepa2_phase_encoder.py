from types import SimpleNamespace

import pytest
import torch
from torch import nn

from metattt.memory import (
    PhaseEmbeddingKey,
    PhaseEncoderBatch,
    VJEPA2PhaseEncoder,
)


class _FakeProcessor:
    def __call__(self, *, videos, return_tensors):
        assert return_tensors == "pt"
        return {"pixel_values_videos": videos.unsqueeze(0)}


class _FakeVJEPA2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.config = SimpleNamespace(tubelet_size=2)

    def get_vision_features(self, *, pixel_values_videos):
        # [clips, four frames, one channel, one, one] -> two tubelets, two
        # spatial tokens per tubelet. Each tubelet carries its mean value.
        values = pixel_values_videos.mean(dim=(2, 3, 4))
        tubelets = values.reshape(values.shape[0], 2, 2).mean(dim=2)
        return tubelets[:, :, None].repeat(1, 1, 2).reshape(values.shape[0], 4, 1)


def _batch() -> PhaseEncoderBatch:
    first_view = torch.tensor([1.0, 1.0, 9.0, 9.0]).reshape(1, 4, 1, 1, 1)
    second_view = torch.tensor([3.0, 3.0, 7.0, 7.0]).reshape(1, 4, 1, 1, 1)
    return PhaseEncoderBatch(
        video=torch.stack((first_view, second_view), dim=1),
        phase_frame_mask=torch.tensor([[1.0, 1.0, 0.0, 0.0]]),
        keys=(PhaseEmbeddingKey("v1", "contact", 0),),
        instructions=("grasp cup",),
        metadata=({},),
    )


def test_vjepa2_adapter_pools_only_masked_tubelets_across_views() -> None:
    adapter = VJEPA2PhaseEncoder(_FakeVJEPA2(), _FakeProcessor())

    output = adapter(_batch())

    # The selected first tubelet is 1 in view 1 and 3 in view 2. The unselected
    # 9/7 context tubelet must not enter the phase embedding.
    assert output.visual_embeddings.shape == (1, 1)
    assert output.visual_embeddings.item() == pytest.approx(2.0)


def test_vjepa2_adapter_preserves_soft_boundary_mass() -> None:
    batch = _batch()
    batch = PhaseEncoderBatch(
        video=batch.video,
        phase_frame_mask=torch.tensor([[1.0, 1.0, 0.5, 0.5]]),
        keys=batch.keys,
        instructions=batch.instructions,
        metadata=batch.metadata,
    )
    output = VJEPA2PhaseEncoder(_FakeVJEPA2(), _FakeProcessor())(batch)

    # Weighted view-mean: first tubelet=2, second tubelet=8, weights 1 and .5.
    assert output.visual_embeddings.item() == pytest.approx(4.0)


def test_vjepa2_adapter_rejects_mismatched_tubelet_configuration() -> None:
    with pytest.raises(ValueError, match="does not match"):
        VJEPA2PhaseEncoder(_FakeVJEPA2(), _FakeProcessor(), tubelet_size=4)


def test_vjepa2_adapter_rejects_invalid_processor_output() -> None:
    adapter = VJEPA2PhaseEncoder(
        _FakeVJEPA2(), lambda **kwargs: {"wrong": torch.zeros(1)}
    )
    with pytest.raises(ValueError, match="pixel_values_videos"):
        adapter(_batch())
