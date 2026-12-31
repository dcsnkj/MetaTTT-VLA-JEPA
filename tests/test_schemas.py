import pytest
import torch

from metattt import FailureContext, PhaseTokenBatch, RetrievedPhaseExperience


def test_failure_context_allows_human_video_without_actions() -> None:
    context = FailureContext(
        episode_id="episode-1",
        instruction="grasp the cup",
        recent_observations=torch.zeros(8, 3, 32, 32),
        recent_actions=None,
        object_labels=("cup",),
        action_semantics=("grasp",),
        phase_distribution=torch.tensor([0.1, 0.8, 0.1]),
        failure_type="contact_dynamics",
        risk_score=0.9,
    )

    assert context.recent_actions is None
    assert context.object_labels == ("cup",)


def test_failure_context_rejects_unnormalized_phase_distribution() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        FailureContext(
            episode_id="episode-1",
            instruction="grasp the cup",
            recent_observations=torch.zeros(2, 3),
            phase_distribution=torch.tensor([0.2, 0.2]),
            failure_type="contact",
            risk_score=1.0,
        )

def test_retrieved_experience_keeps_context_frames_out_of_loss_mask() -> None:
    experience = RetrievedPhaseExperience(
        video_id="human-17",
        frames=torch.zeros(2, 6, 3, 16, 16),
        phase_frame_mask=torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
        phase_name="contact",
        phase_confidence=0.95,
        retrieval_score=0.8,
        instruction="establish stable cup contact",
    )

    assert experience.frames.shape[1] == 6
    assert experience.phase_frame_mask.sum().item() == 2


def test_phase_token_batch_validates_batch_aligned_metadata() -> None:
    batch = PhaseTokenBatch(
        video=torch.zeros(2, 2, 8, 3, 16, 16),
        phase_token_mask=torch.ones(2, 4),
        retrieval_weight=torch.tensor([0.7, 0.3]),
        lang=("grasp cup", "grasp mug"),
        video_id=("v1", "v2"),
    )

    assert batch.video.shape[0] == len(batch.video_id)


def test_phase_token_batch_rejects_negative_retrieval_weight() -> None:
    with pytest.raises(ValueError, match="retrieval_weight"):
        PhaseTokenBatch(
            video=torch.zeros(1, 2, 8, 3, 16, 16),
            phase_token_mask=torch.ones(1, 4),
            retrieval_weight=torch.tensor([-1.0]),
            lang=("grasp cup",),
            video_id=("v1",),
        )
