"""Reproducible MetaX C500 smoke test for the complete M1 synthetic path."""

from __future__ import annotations

import json

import torch

from metattt.backbones import (
    phase_token_batch_to_vla_examples,
    vla_jepa_world_loss_from_flat_tokens,
)
from metattt.data import (
    PhaseSelection,
    PhaseVideoCollator,
    PhaseVideoDataset,
    PhaseWindowConfig,
)
from metattt.memory import PhaseManifest, PhaseSpan, VideoRecord


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("this smoke test requires the MetaX CUDA-compatible device")

    manifest = PhaseManifest(
        [
            VideoRecord(
                video_id="synthetic-contact",
                video_path="synthetic.mp4",
                num_frames=8,
                fps=30.0,
                instruction="grasp the cup",
                phase_spans=(PhaseSpan("contact", 2, 4),),
            )
        ]
    )

    def decoder(_path: str, indices: tuple[int, ...]) -> torch.Tensor:
        return torch.tensor(indices, dtype=torch.uint8).view(1, 8, 1, 1, 1).expand(
            2, 8, 3, 4, 4
        )

    dataset = PhaseVideoDataset(
        manifest,
        [PhaseSelection("synthetic-contact", "contact")],
        decoder,
        PhaseWindowConfig(num_frames=8, pre_context_frames=2, post_context_frames=4),
    )
    batch = PhaseVideoCollator(tubelet_size=2)([dataset[0]])
    examples = phase_token_batch_to_vla_examples(batch)
    assert "action" not in examples[0]

    device = torch.device("cuda:0")
    prediction = torch.zeros(1, 6, 4, device=device, dtype=torch.bfloat16, requires_grad=True)
    target = torch.ones_like(prediction)
    phase_loss, diagnostics = vla_jepa_world_loss_from_flat_tokens(
        prediction,
        target,
        batch.phase_token_mask.to(device),
        target_temporal_steps=3,
        retrieval_weight=batch.retrieval_weight.to(device),
    )
    phase_loss.backward()
    gradient = prediction.grad.reshape(1, 3, 2, 4)
    selected_gradient = float(gradient[:, 0].abs().sum().cpu())
    context_gradient = float(gradient[:, 1:].abs().sum().cpu())
    assert selected_gradient > 0
    assert context_gradient == 0

    full_loss, full_diagnostics = vla_jepa_world_loss_from_flat_tokens(
        prediction.detach(),
        target,
        None,
        target_temporal_steps=3,
    )
    assert full_diagnostics is None
    assert diagnostics is not None
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "video_shape": list(batch.video.shape),
                "target_mask": batch.phase_token_mask.tolist(),
                "phase_loss": float(phase_loss.detach().cpu()),
                "full_loss": float(full_loss.detach().cpu()),
                "selected_gradient": selected_gradient,
                "context_gradient": context_gradient,
            }
        )
    )


if __name__ == "__main__":
    main()
