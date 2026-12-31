import pytest
import torch

from metattt.data import (
    PhaseSelection,
    PhaseVideoCollator,
    PhaseVideoDataset,
    PhaseWindowConfig,
)
from metattt.losses import phase_masked_jepa_l1_loss
from metattt.memory import PhaseManifest, PhaseSpan, VideoRecord


def _manifest() -> PhaseManifest:
    return PhaseManifest(
        [
            VideoRecord(
                video_id="short-contact",
                video_path="a.mp4",
                num_frames=8,
                fps=30.0,
                instruction="grasp cup",
                phase_spans=(PhaseSpan("contact", 2, 4, confidence=0.9),),
            ),
            VideoRecord(
                video_id="long-contact",
                video_path="b.mp4",
                num_frames=8,
                fps=30.0,
                instruction="grasp mug",
                phase_spans=(PhaseSpan("contact", 2, 8, confidence=0.8),),
            ),
        ]
    )


def _decoder(_path: str, indices: tuple[int, ...]) -> torch.Tensor:
    values = torch.tensor(indices, dtype=torch.float32).view(1, len(indices), 1, 1, 1)
    return values.expand(2, len(indices), 3, 2, 2).clone()


def test_dataset_decodes_fixed_window_without_action_labels() -> None:
    dataset = PhaseVideoDataset(
        _manifest(),
        [PhaseSelection("short-contact", "contact", retrieval_score=100.0)],
        _decoder,
        PhaseWindowConfig(num_frames=8, pre_context_frames=2, post_context_frames=4),
    )

    experience = dataset[0]

    assert experience.frames.shape == (2, 8, 3, 2, 2)
    assert experience.phase_frame_mask.tolist() == [0, 0, 1, 1, 0, 0, 0, 0]
    assert "action" not in experience.metadata
    assert experience.metadata["sampled_original_frames"] == tuple(range(8))


def test_collator_outputs_future_mask_and_uniform_weights_by_default() -> None:
    dataset = PhaseVideoDataset(
        _manifest(),
        [
            PhaseSelection("short-contact", "contact", retrieval_score=-5.0),
            PhaseSelection("long-contact", "contact", retrieval_score=20.0),
        ],
        _decoder,
        PhaseWindowConfig(num_frames=8, pre_context_frames=2, post_context_frames=4),
    )
    collate = PhaseVideoCollator(tubelet_size=2)

    batch = collate([dataset[0], dataset[1]])

    assert batch.video.shape == (2, 2, 8, 3, 2, 2)
    torch.testing.assert_close(
        batch.phase_token_mask,
        torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
    )
    torch.testing.assert_close(batch.retrieval_weight, torch.ones(2))
    assert batch.lang == ("grasp cup", "grasp mug")


def test_context_is_retained_but_excluded_from_future_latent_gradients() -> None:
    dataset = PhaseVideoDataset(
        _manifest(),
        [PhaseSelection("short-contact", "contact")],
        _decoder,
        PhaseWindowConfig(num_frames=8, pre_context_frames=2, post_context_frames=4),
    )
    batch = PhaseVideoCollator(tubelet_size=2)([dataset[0]])
    prediction = torch.zeros(1, 3, 1, 1, requires_grad=True)
    target = torch.ones_like(prediction)

    phase_masked_jepa_l1_loss(
        prediction,
        target,
        batch.phase_token_mask,
        retrieval_weight=batch.retrieval_weight,
    ).loss.backward()

    assert prediction.grad is not None
    assert prediction.grad[:, 0].abs().sum() > 0
    torch.testing.assert_close(prediction.grad[:, 1:], torch.zeros_like(prediction.grad[:, 1:]))


def test_tubelet_boundary_overlap_becomes_soft_temporal_weight() -> None:
    manifest = PhaseManifest(
        [
            VideoRecord(
                video_id="boundary",
                video_path="boundary.mp4",
                num_frames=8,
                fps=30.0,
                instruction="touch cup",
                phase_spans=(PhaseSpan("contact", 1, 5),),
            )
        ]
    )
    dataset = PhaseVideoDataset(
        manifest,
        [PhaseSelection("boundary", "contact")],
        _decoder,
        PhaseWindowConfig(num_frames=8, pre_context_frames=1, post_context_frames=3),
    )

    batch = PhaseVideoCollator(tubelet_size=2)([dataset[0]])

    # Encoded mask is [0.5, 1.0, 0.5, 0.0]; VLA-JEPA predicts steps 1:.
    torch.testing.assert_close(batch.phase_token_mask, torch.tensor([[1.0, 0.5, 0.0]]))


def test_unequal_phase_lengths_receive_equal_video_level_weight() -> None:
    dataset = PhaseVideoDataset(
        _manifest(),
        [PhaseSelection("short-contact", "contact"), PhaseSelection("long-contact", "contact")],
        _decoder,
        PhaseWindowConfig(num_frames=8, pre_context_frames=2, post_context_frames=4),
    )
    batch = PhaseVideoCollator(tubelet_size=2)([dataset[0], dataset[1]])
    prediction = torch.zeros(2, 3, 1, 1)
    target = torch.zeros_like(prediction)
    target[0] = 2.0
    target[1] = 6.0

    output = phase_masked_jepa_l1_loss(
        prediction,
        target,
        batch.phase_token_mask,
        retrieval_weight=batch.retrieval_weight,
    )

    torch.testing.assert_close(output.phase_loss_per_video, torch.tensor([2.0, 6.0]))
    torch.testing.assert_close(output.loss, torch.tensor(4.0))


def test_missing_phase_fails_during_dataset_construction() -> None:
    with pytest.raises(KeyError, match="has no phase"):
        PhaseVideoDataset(
            _manifest(),
            [PhaseSelection("short-contact", "release")],
            _decoder,
            PhaseWindowConfig(num_frames=8, pre_context_frames=2, post_context_frames=2),
        )


def test_phase_that_only_occupies_context_step_is_rejected_after_alignment() -> None:
    manifest = PhaseManifest(
        [
            VideoRecord(
                video_id="first-step",
                video_path="first.mp4",
                num_frames=8,
                fps=30.0,
                instruction="touch cup",
                phase_spans=(PhaseSpan("contact", 0, 2),),
            )
        ]
    )
    dataset = PhaseVideoDataset(
        manifest,
        [PhaseSelection("first-step", "contact")],
        _decoder,
        PhaseWindowConfig(num_frames=8, pre_context_frames=0, post_context_frames=6),
    )

    with pytest.raises(ValueError, match="disappears after tubelet alignment"):
        PhaseVideoCollator(tubelet_size=2)([dataset[0]])


def test_explicit_full_video_control_samples_whole_clip_and_masks_all_future() -> None:
    manifest = PhaseManifest(
        [
            VideoRecord(
                video_id="long-source",
                video_path="long.mp4",
                num_frames=24,
                fps=30.0,
                instruction="grasp cup",
                phase_spans=(PhaseSpan("contact", 9, 12),),
            )
        ]
    )
    dataset = PhaseVideoDataset(
        manifest,
        [PhaseSelection("long-source", "contact")],
        _decoder,
        PhaseWindowConfig(num_frames=8, pre_context_frames=2, post_context_frames=2),
        sampling_scope="full_video",
    )

    experience = dataset[0]
    batch = PhaseVideoCollator(tubelet_size=2)([experience])

    assert experience.metadata["sampling_scope"] == "full_video"
    assert experience.metadata["sampled_original_frames"] == (
        1,
        4,
        7,
        10,
        13,
        16,
        19,
        22,
    )
    assert experience.phase_frame_mask.tolist() == [1.0] * 8
    assert batch.phase_token_mask.tolist() == [[1.0, 1.0, 1.0]]
