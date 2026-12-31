import torch

from metattt.data import PhaseVideoCollator, PhaseWindowConfig
from metattt.diagnostics import OracleObservation, OraclePhaseMonitor
from metattt.evaluation import (
    M5Condition,
    encode_m5_query_video,
    prepare_m5_condition_from_diagnosis,
)
from metattt.memory import (
    PhaseEmbeddingEntry,
    PhaseEmbeddingIndex,
    PhaseEncoderOutput,
    PhaseManifest,
    PhaseRetrievalConfig,
    PhaseSpan,
    VideoRecord,
)


def test_live_query_uses_every_recent_frame_and_returns_cpu_float32() -> None:
    seen = {}

    def encoder(batch):
        seen["mask"] = batch.phase_frame_mask.clone()
        seen["shape"] = tuple(batch.video.shape)
        return PhaseEncoderOutput(batch.video.float().mean(dim=(1, 2, 3, 4, 5)).view(1, 1))

    video = torch.arange(1 * 8 * 3 * 2 * 2, dtype=torch.uint8).reshape(1, 8, 3, 2, 2)
    query = encode_m5_query_video(
        video,
        phase_name="contact",
        instruction="grasp the cup",
        encoder=encoder,
    )

    assert seen["shape"] == (1, 1, 8, 3, 2, 2)
    assert torch.equal(seen["mask"], torch.ones(1, 8))
    assert query.device.type == "cpu"
    assert query.dtype == torch.float32
    assert query.shape == (1,)


def _diagnosis():
    monitor = OraclePhaseMonitor(episode_id="episode", instruction="grasp the cup")
    monitor.update(
        OracleObservation(
            episode_id="episode",
            step_index=0,
            eef_object_distance=0.01,
            target_contact=True,
            gripper_closed=False,
            stable_grasp=False,
            task_success=False,
            object_labels=("cup",),
            action_semantics=("grasp",),
        )
    )
    return monitor.update(
        OracleObservation(
            episode_id="episode",
            step_index=1,
            eef_object_distance=0.02,
            target_contact=False,
            gripper_closed=False,
            stable_grasp=False,
            task_success=False,
            object_labels=("cup",),
            action_semantics=("grasp",),
        )
    )


def _index() -> PhaseEmbeddingIndex:
    videos = []
    entries = []
    for index, video_id in enumerate(("bank-a", "bank-b", "bank-c")):
        videos.append(
            VideoRecord(
                video_id=video_id,
                video_path=f"{video_id}.mp4",
                num_frames=24,
                fps=20.0,
                instruction="grasp the cup",
                object_labels=("cup",),
                action_labels=("grasp",),
                phase_spans=(
                    PhaseSpan("pre_contact", 2, 6),
                    PhaseSpan("contact", 6, 10),
                ),
            )
        )
        entries.extend(
            (
                PhaseEmbeddingEntry(
                    video_id,
                    "pre_contact",
                    0,
                    torch.tensor([0.0, 1.0 + index * 0.01]),
                ),
                PhaseEmbeddingEntry(
                    video_id,
                    "contact",
                    0,
                    torch.tensor([1.0, index * 0.05]),
                    failure_types=("unstable_contact",),
                ),
            )
        )
    manifest = PhaseManifest(videos)
    return PhaseEmbeddingIndex(manifest, entries)


def _decoder(_path: str, indices: tuple[int, ...]) -> torch.Tensor:
    values = torch.tensor(indices, dtype=torch.uint8).view(1, len(indices), 1, 1, 1)
    return values.expand(2, len(indices), 3, 2, 2).clone()


def test_accepted_diagnosis_retrieves_locks_and_builds_condition_data() -> None:
    diagnosis = _diagnosis()
    assert diagnosis.should_adapt

    prepared = prepare_m5_condition_from_diagnosis(
        diagnosis,
        condition=M5Condition.WRONG_PHASE,
        query_visual_embedding=torch.tensor([1.0, 0.0]),
        index=_index(),
        retrieval_config=PhaseRetrievalConfig(
            top_k=3,
            diversity_fields=(),
        ),
        decoder=_decoder,
        window_config=PhaseWindowConfig(
            num_frames=8, pre_context_frames=2, post_context_frames=2
        ),
        collator=PhaseVideoCollator(tubelet_size=2),
        checkpoint_id="checkpoint",
        suite="libero_spatial",
        task_id=0,
        init_state_id=0,
        action_seed=7,
        max_policy_steps=250,
        num_wait_steps=10,
        action_chunk_size=7,
        trigger_policy_step=1,
        wrong_phase_name="pre_contact",
        wrong_phase_span_index=0,
        update_steps=3,
        learning_rate=1e-5,
        random_token_seed=107,
        contact_perturbation_mode="hold_open_after_contact",
        contact_perturbation_steps=5,
    )

    assert prepared.query.phase_name == "contact"
    assert prepared.query.failure_types == ("unstable_contact",)
    assert len(prepared.retrieval_results) == 3
    assert all(result.phase_name == "contact" for result in prepared.retrieval_results)
    assert len(prepared.lock.train_selections) == 2
    assert len(prepared.lock.validation_selections) == 1
    assert set(prepared.batches.train_batch.video_id).isdisjoint(
        prepared.batches.validation_batch.video_id
    )
    assert (
        prepared.batches.actual_train_token_mass
        == prepared.batches.reference_train_token_mass
    )
    report = prepared.as_report_dict()
    assert report["experiment_lock"]["lock_id"] == prepared.lock.lock_id
    assert report["experiment_lock"]["contact_perturbation_mode"] == (
        "hold_open_after_contact"
    )
    assert report["experiment_lock"]["contact_perturbation_steps"] == 5
    assert report["condition_data"]["condition"] == "wrong_phase"
