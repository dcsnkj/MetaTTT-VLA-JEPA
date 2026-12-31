import pytest
import torch

from metattt.data import PhaseVideoCollator, PhaseWindowConfig
from metattt.evaluation import (
    LockedPhaseSelection,
    M5Condition,
    M5ExperimentLock,
    build_m5_condition_batches,
    matched_random_token_mask,
)
from metattt.memory import PhaseManifest, PhaseSpan, VideoRecord


def _manifest() -> PhaseManifest:
    return PhaseManifest(
        [
            VideoRecord(
                video_id=video_id,
                video_path=f"{video_id}.mp4",
                num_frames=24,
                fps=20.0,
                instruction="grasp the cup",
                phase_spans=(
                    PhaseSpan("pre_contact", 2, 6),
                    PhaseSpan("contact", 6, 10),
                ),
            )
            for video_id in ("train-a", "train-b", "validation-c")
        ]
    )


def _decoder(_path: str, indices: tuple[int, ...]) -> torch.Tensor:
    values = torch.tensor(indices, dtype=torch.uint8).view(1, len(indices), 1, 1, 1)
    return values.expand(2, len(indices), 3, 2, 2).clone()


def _lock(**updates) -> M5ExperimentLock:
    values = dict(
        checkpoint_id="checkpoint-revision-and-config",
        suite="libero_spatial",
        task_id=0,
        init_state_id=0,
        action_seed=7,
        max_policy_steps=250,
        num_wait_steps=10,
        action_chunk_size=7,
        trigger_policy_step=40,
        diagnosed_phase="contact",
        train_selections=(
            LockedPhaseSelection("train-a", "contact", 0, 1.2),
            LockedPhaseSelection("train-b", "contact", 0, 1.1),
        ),
        validation_selections=(
            LockedPhaseSelection("validation-c", "contact", 0, 0.9),
        ),
        wrong_phase_name="pre_contact",
        wrong_phase_span_index=0,
        num_frames=8,
        tubelet_size=2,
        update_steps=3,
        learning_rate=1e-5,
        random_token_seed=104,
    )
    values.update(updates)
    return M5ExperimentLock(**values)


def _build(condition: M5Condition, *, lock: M5ExperimentLock | None = None):
    return build_m5_condition_batches(
        lock or _lock(),
        condition,
        manifest=_manifest(),
        decoder=_decoder,
        window_config=PhaseWindowConfig(
            num_frames=8,
            pre_context_frames=2,
            post_context_frames=2,
        ),
        collator=PhaseVideoCollator(tubelet_size=2),
    )


def test_lock_fingerprint_is_stable_and_condition_independent() -> None:
    first = _lock()
    second = _lock()

    assert first.lock_id == second.lock_id
    assert first.lock_id != _lock(init_state_id=1).lock_id
    assert first.lock_id != _lock(
        contact_perturbation_mode="hold_open_after_contact",
        contact_perturbation_steps=5,
    ).lock_id
    stable_grasp_lock = _lock(
        contact_perturbation_mode="hold_open_after_contact_and_stable_grasp",
        contact_perturbation_steps=20,
    )
    assert stable_grasp_lock.contact_perturbation_steps == 20
    assert stable_grasp_lock.lock_id != first.lock_id
    assert len(first.lock_id) == 64


def test_lock_rejects_video_leakage_and_phase_drift() -> None:
    with pytest.raises(ValueError, match="unique videos"):
        _lock(
            validation_selections=(
                LockedPhaseSelection("train-a", "contact", 0, 0.9),
            )
        )
    with pytest.raises(ValueError, match="diagnosed_phase"):
        _lock(
            validation_selections=(
                LockedPhaseSelection("validation-c", "approach", 0, 0.9),
            )
        )
    with pytest.raises(ValueError, match="must be zero"):
        _lock(contact_perturbation_steps=5)
    with pytest.raises(ValueError, match="requires positive steps"):
        _lock(contact_perturbation_mode="hold_open_after_contact")


def test_no_ttt_condition_has_no_hidden_data_or_update() -> None:
    plan = _build(M5Condition.NO_TTT)

    assert not plan.spec.adapts
    assert plan.train_batch is None
    assert plan.validation_batch is None
    assert plan.actual_train_token_mass == ()


def test_correct_full_wrong_and_random_conditions_share_locked_sources() -> None:
    plans = {
        condition: _build(condition)
        for condition in (
            M5Condition.CORRECT_PHASE,
            M5Condition.FULL_VIDEO,
            M5Condition.WRONG_PHASE,
            M5Condition.SAME_COUNT_RANDOM,
        )
    }

    assert len({plan.lock_id for plan in plans.values()}) == 1
    assert {plan.train_batch.video_id for plan in plans.values()} == {
        ("train-a", "train-b")
    }
    assert {plan.validation_batch.video_id for plan in plans.values()} == {
        ("validation-c",)
    }
    assert all(
        set(plan.train_batch.video_id).isdisjoint(plan.validation_batch.video_id)
        for plan in plans.values()
    )

    correct = plans[M5Condition.CORRECT_PHASE]
    full = plans[M5Condition.FULL_VIDEO]
    wrong = plans[M5Condition.WRONG_PHASE]
    random = plans[M5Condition.SAME_COUNT_RANDOM]
    assert correct.actual_train_token_mass == correct.reference_train_token_mass
    assert wrong.actual_train_token_mass == correct.reference_train_token_mass
    assert random.actual_train_token_mass == correct.reference_train_token_mass
    assert all(
        actual > reference
        for actual, reference in zip(
            full.actual_train_token_mass, full.reference_train_token_mass
        )
    )
    assert full.spec.token_budget_protocol == "fixed_video_explicit"
    assert wrong.spec.token_budget_protocol == "matched_phase_token_mass"
    assert {window["phase_name"] for window in wrong.train_windows} == {
        "pre_contact"
    }
    assert {window["sampling_scope"] for window in full.train_windows} == {
        "full_video"
    }
    assert full.train_windows[0]["sampled_original_frames"] == [
        1,
        4,
        7,
        10,
        13,
        16,
        19,
        22,
    ]


def test_matched_random_mask_is_deterministic_and_preserves_soft_mass() -> None:
    reference = torch.tensor([[0.0, 0.5, 1.0], [0.2, 0.0, 1.0]])

    first = matched_random_token_mask(reference, seed=17)
    second = matched_random_token_mask(reference, seed=17)

    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(
        first.sum(dim=1), reference.sum(dim=1), rtol=0, atol=1e-7
    )
    assert ((first >= 0) & (first <= 1)).all()


def test_random_condition_rejects_mask_identical_to_correct_phase() -> None:
    with pytest.raises(ValueError, match="identical to the correct-phase mask"):
        _build(
            M5Condition.SAME_COUNT_RANDOM,
            lock=_lock(random_token_seed=7),
        )


def test_wrong_phase_fails_when_it_cannot_supply_matched_token_mass() -> None:
    manifest = _manifest()
    sparse = VideoRecord(
        video_id="train-a",
        video_path="train-a.mp4",
        num_frames=24,
        fps=20.0,
        instruction="grasp the cup",
        phase_spans=(PhaseSpan("pre_contact", 2, 3), PhaseSpan("contact", 6, 10)),
    )
    manifest = PhaseManifest(
        [sparse, manifest["train-b"], manifest["validation-c"]]
    )

    with pytest.raises(ValueError, match="cannot match reference mass"):
        build_m5_condition_batches(
            _lock(),
            M5Condition.WRONG_PHASE,
            manifest=manifest,
            decoder=_decoder,
            window_config=PhaseWindowConfig(
                num_frames=8, pre_context_frames=2, post_context_frames=2
            ),
            collator=PhaseVideoCollator(tubelet_size=2),
        )
