import torch

import pytest

from metattt.memory import (
    CallablePhaseEncoder,
    PhaseEmbeddingEntry,
    PhaseEmbeddingKey,
    PhaseEncoderBatch,
    PhaseEncoderOutput,
    collate_phase_encoder_batch,
    encode_phase_batches,
    load_phase_embedding_cache,
    phase_visual_entries_fingerprint,
    save_phase_embedding_cache,
)
from metattt.schemas import RetrievedPhaseExperience


def _experience(
    video_id: str,
    mask,
    *,
    span_index: int = 0,
    phase_name: str = "contact",
) -> RetrievedPhaseExperience:
    values = torch.arange(8, dtype=torch.float32).view(1, 4, 1, 1, 2)
    return RetrievedPhaseExperience(
        video_id=video_id,
        frames=values,
        phase_frame_mask=torch.tensor(mask, dtype=torch.float32),
        phase_name=phase_name,
        phase_confidence=0.9,
        retrieval_score=1.0,
        instruction="grasp the cup",
        metadata={
            "span_index": span_index,
            "failure_types": ["slip"],
            "capability_labels": ["stable-contact"],
            "domain_labels": ["tabletop"],
            "visual_embedding_id": f"{video_id}-{phase_name}-{span_index}",
        },
    )


def _masked_encoder(video: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    frame_features = video.mean(dim=(1, 3, 4, 5))
    pooled = (frame_features * mask).sum(dim=1) / mask.sum(dim=1)
    return torch.stack((pooled, torch.ones_like(pooled)), dim=1)


def test_encoder_batch_keeps_context_but_pools_only_target_phase() -> None:
    first = _experience("v1", [0, 1, 0, 0])
    second = _experience("v2", [0, 0, 1, 0])
    batch = collate_phase_encoder_batch([first, second])
    encoder = CallablePhaseEncoder(_masked_encoder)

    entries = encode_phase_batches([batch], encoder)

    assert batch.video.shape == (2, 1, 4, 1, 1, 2)
    assert [entry.video_id for entry in entries] == ["v1", "v2"]
    assert not torch.equal(entries[0].visual_embedding, entries[1].visual_embedding)
    assert entries[0].failure_types == ("slip",)
    assert entries[0].metadata["visual_embedding_id"] == "v1-contact-0"


def test_encoder_runs_under_inference_mode_and_supports_semantic_vectors() -> None:
    batch = collate_phase_encoder_batch([_experience("v1", [0, 1, 1, 0])])
    inference_flags = []

    def visual(video, mask):
        inference_flags.append(torch.is_inference_mode_enabled())
        return _masked_encoder(video, mask)

    encoder = CallablePhaseEncoder(
        visual,
        semantic_encoder=lambda instructions: torch.tensor([[0.0, 2.0]]),
    )
    entries = encode_phase_batches([batch], encoder)

    assert inference_flags == [True]
    assert entries[0].semantic_embedding is not None
    assert entries[0].semantic_embedding.tolist() == pytest.approx([0.0, 1.0])


def test_phase_encoder_output_rejects_wrong_shape_and_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="shape"):
        PhaseEncoderOutput(torch.ones(2)).validate(1)
    with pytest.raises(ValueError, match="finite"):
        PhaseEncoderOutput(torch.tensor([[float("nan"), 1.0]])).validate(1)


def test_encoder_batch_rejects_empty_phase_mass() -> None:
    with pytest.raises(ValueError, match="target-phase mass"):
        PhaseEncoderBatch(
            video=torch.zeros(1, 1, 4, 3, 2, 2),
            phase_frame_mask=torch.zeros(1, 4),
            keys=(PhaseEmbeddingKey("v1", "contact", 0),),
            instructions=("grasp",),
            metadata=({},),
        )


def test_duplicate_phase_occurrences_across_batches_are_rejected() -> None:
    batch = collate_phase_encoder_batch([_experience("v1", [0, 1, 0, 0])])
    encoder = CallablePhaseEncoder(_masked_encoder)
    with pytest.raises(ValueError, match="duplicate encoded phase"):
        encode_phase_batches([batch, batch], encoder)


def test_embedding_cache_round_trip_supports_optional_semantic_vectors(tmp_path) -> None:
    entries = (
        PhaseEmbeddingEntry(
            "v1",
            "contact",
            0,
            torch.tensor([2.0, 0.0]),
            torch.tensor([0.0, 3.0]),
            failure_types=("slip",),
            metadata={"scene_id": "kitchen-a"},
        ),
        PhaseEmbeddingEntry(
            "v2",
            "contact",
            0,
            torch.tensor([0.0, 4.0]),
            metadata={"scene_id": "kitchen-b"},
        ),
    )
    path = tmp_path / "phase_embeddings.pt"

    save_phase_embedding_cache(path, entries)
    restored = load_phase_embedding_cache(path)

    assert [entry.video_id for entry in restored] == ["v1", "v2"]
    assert restored[0].visual_embedding.tolist() == pytest.approx([1.0, 0.0])
    assert restored[0].semantic_embedding.tolist() == pytest.approx([0.0, 1.0])
    assert restored[1].semantic_embedding is None
    assert restored[0].metadata == {"scene_id": "kitchen-a"}
    assert phase_visual_entries_fingerprint(restored) == phase_visual_entries_fingerprint(
        entries
    )


def test_embedding_cache_requires_json_metadata(tmp_path) -> None:
    entry = PhaseEmbeddingEntry(
        "v1",
        "contact",
        0,
        torch.tensor([1.0, 0.0]),
        metadata={"not_json": object()},
    )
    with pytest.raises(ValueError, match="JSON serializable"):
        save_phase_embedding_cache(tmp_path / "bad.pt", [entry])
