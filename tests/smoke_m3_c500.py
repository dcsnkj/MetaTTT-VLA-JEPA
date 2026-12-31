"""C500 smoke test for phase-masked V-JEPA2 retrieval embeddings."""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch
from torch import nn

from metattt.memory import (
    PhaseEmbeddingIndex,
    PhaseEmbeddingKey,
    PhaseEncoderBatch,
    PhaseManifest,
    PhaseRetrievalConfig,
    PhaseRetrievalQuery,
    PhaseSpan,
    VJEPA2PhaseEncoder,
    VideoRecord,
    encode_phase_batches,
)


class SyntheticProcessor:
    def __call__(self, *, videos, return_tensors):
        if return_tensors != "pt":
            raise ValueError("return_tensors must be pt")
        return {"pixel_values_videos": videos.unsqueeze(0)}


class SyntheticVJEPA2(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros((), device=device), requires_grad=False)
        self.config = SimpleNamespace(tubelet_size=2)

    def get_vision_features(self, *, pixel_values_videos):
        temporal = pixel_values_videos.mean(dim=(2, 3, 4))
        tubelets = temporal.reshape(temporal.shape[0], 2, 2).mean(dim=2)
        first = torch.stack((tubelets, torch.ones_like(tubelets)), dim=-1)
        second = first + torch.tensor([0.0, 1.0], device=first.device)
        return torch.stack((first, second), dim=2).reshape(temporal.shape[0], 4, 2)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("MetaX/CUDA-compatible device is required")
    device = torch.device("cuda:0")
    values = torch.tensor(
        [
            [[[[[1.0]]], [[[1.0]]], [[[5.0]]], [[[5.0]]]]],
            [[[[[3.0]]], [[[3.0]]], [[[1.0]]], [[[1.0]]]]],
        ],
        dtype=torch.float32,
    )
    batch = PhaseEncoderBatch(
        video=values,
        phase_frame_mask=torch.tensor([[1.0, 1.0, 0.0, 0.0]]).repeat(2, 1),
        keys=(
            PhaseEmbeddingKey("v1", "contact", 0),
            PhaseEmbeddingKey("v2", "contact", 0),
        ),
        instructions=("grasp cup", "grasp cup"),
        metadata=(
            {"failure_types": ["slip"]},
            {"failure_types": ["slip"]},
        ),
    )
    encoder = VJEPA2PhaseEncoder(
        SyntheticVJEPA2(device), SyntheticProcessor()
    )
    entries = encode_phase_batches([batch], encoder)
    manifest = PhaseManifest(
        [
            VideoRecord(
                video_id=key.video_id,
                video_path=f"{key.video_id}.mp4",
                num_frames=4,
                fps=30.0,
                instruction="grasp cup",
                phase_spans=(PhaseSpan("contact", 0, 2),),
                object_labels=("cup",),
                action_labels=("grasp",),
            )
            for key in batch.keys
        ]
    )
    index = PhaseEmbeddingIndex(manifest, entries)
    results = index.search(
        PhaseRetrievalQuery(
            phase_name="contact",
            visual_embedding=entries[0].visual_embedding,
            object_labels=("cup",),
            action_labels=("grasp",),
            failure_types=("slip",),
        ),
        PhaseRetrievalConfig(top_k=2),
    )
    if results[0].video_id != "v1":
        raise RuntimeError("exact phase retrieval did not rank the matching clip first")
    print(
        json.dumps(
            {
                "device": str(device),
                "entry_count": len(entries),
                "embedding_dimension": entries[0].visual_embedding.numel(),
                "top_video": results[0].video_id,
                "top_phase": results[0].phase_name,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
