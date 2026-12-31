import pytest

from metattt.data import PhaseWindowConfig, plan_full_video_window, plan_phase_window
from metattt.memory import PhaseSpan, VideoRecord


def _video(num_frames: int = 8, spans: tuple[PhaseSpan, ...] | None = None) -> VideoRecord:
    return VideoRecord(
        video_id="v1",
        video_path="v1.mp4",
        num_frames=num_frames,
        fps=30.0,
        instruction="grasp cup",
        phase_spans=spans or (PhaseSpan("contact", 2, 6),),
    )


def test_window_keeps_pre_and_post_context_but_masks_only_target() -> None:
    plan = plan_phase_window(
        _video(),
        "contact",
        PhaseWindowConfig(num_frames=8, pre_context_frames=2, post_context_frames=2),
    )

    assert plan.original_frame_indices == tuple(range(8))
    assert plan.phase_frame_weights == (0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0)
    assert plan.original_to_decoded[2] == (2,)


def test_soft_window_adds_only_configured_boundary_margin() -> None:
    plan = plan_phase_window(
        _video(spans=(PhaseSpan("contact", 3, 5),)),
        "contact",
        PhaseWindowConfig(
            num_frames=8,
            pre_context_frames=3,
            post_context_frames=3,
            mask_mode="soft",
            soft_boundary_frames=1,
        ),
    )

    assert plan.phase_frame_weights == (0.0, 0.0, 0.5, 1.0, 1.0, 0.5, 0.0, 0.0)


def test_selects_requested_occurrence_of_repeated_phase() -> None:
    video = _video(
        num_frames=12,
        spans=(PhaseSpan("contact", 2, 4), PhaseSpan("contact", 8, 10)),
    )
    plan = plan_phase_window(
        video,
        "contact",
        PhaseWindowConfig(num_frames=4, pre_context_frames=1, post_context_frames=1),
        span_index=1,
    )

    assert plan.span.start_frame == 8
    assert plan.original_frame_indices == (7, 8, 9, 10)


def test_short_video_errors_by_default() -> None:
    with pytest.raises(ValueError, match="fewer than required"):
        plan_phase_window(
            _video(num_frames=3, spans=(PhaseSpan("contact", 1, 2),)),
            "contact",
            PhaseWindowConfig(num_frames=5, pre_context_frames=1, post_context_frames=1),
        )


def test_repeat_policy_is_explicit_and_mapping_preserves_duplicates() -> None:
    plan = plan_phase_window(
        _video(num_frames=3, spans=(PhaseSpan("contact", 1, 2),)),
        "contact",
        PhaseWindowConfig(
            num_frames=5,
            pre_context_frames=1,
            post_context_frames=1,
            short_video_policy="repeat",
        ),
    )

    assert plan.original_frame_indices == (0, 0, 1, 2, 2)
    assert plan.original_to_decoded == {0: (0, 1), 1: (2,), 2: (3, 4)}


def test_missing_phase_and_bad_span_index_fail_before_decode() -> None:
    config = PhaseWindowConfig(num_frames=4, pre_context_frames=1, post_context_frames=1)
    with pytest.raises(KeyError, match="has no phase"):
        plan_phase_window(_video(), "release", config)
    with pytest.raises(IndexError, match="span_index"):
        plan_phase_window(_video(), "contact", config, span_index=4)


def test_full_video_window_spans_complete_source_clip() -> None:
    plan = plan_full_video_window(_video(num_frames=24), num_frames=8)

    assert plan.original_frame_indices == (1, 4, 7, 10, 13, 16, 19, 22)
    assert min(plan.original_frame_indices) < 3
    assert max(plan.original_frame_indices) >= 21
    assert plan.original_to_decoded[10] == (3,)


def test_full_video_window_requires_explicit_short_video_repeat() -> None:
    video = _video(num_frames=4, spans=(PhaseSpan("contact", 1, 3),))

    with pytest.raises(ValueError, match="fewer than required"):
        plan_full_video_window(video, num_frames=8)

    plan = plan_full_video_window(
        video, num_frames=8, short_video_policy="repeat"
    )
    assert len(plan.original_frame_indices) == 8
    assert set(plan.original_frame_indices) == {0, 1, 2, 3}
