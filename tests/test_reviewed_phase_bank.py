from __future__ import annotations

import pytest

from metattt.data import (
    ImageSequenceFrameDecoder,
    MultiViewImageSequenceFrameDecoder,
    build_phase_bank_decoder,
)
from metattt.memory import PhaseManifest, PhaseSpan, VideoRecord
from metattt.scripts.build_reviewed_phase_bank import validate_reviewed_manifest


def _manifest(*, independent: bool = True, encoded: bool = False) -> PhaseManifest:
    return PhaseManifest(
        [
            VideoRecord(
                video_id="reviewed-1",
                video_path="/tmp/reviewed-1",
                num_frames=8,
                fps=20.0,
                instruction="move the object",
                phase_spans=(
                    PhaseSpan(
                        "contact",
                        2,
                        5,
                        metadata={
                            "independent_human_verified": independent,
                            "paper_use_status": "review_complete",
                        },
                    ),
                ),
                source="robot_history",
                viewpoint="multi_view",
                metadata={
                    "bundle_id": "blind-phase-review-test",
                    "annotations_sha256": "a" * 64,
                    "independent_human_verified": independent,
                    "paper_use_status": "review_complete",
                    "decoder": "multi_view_image_sequence",
                    "required_views": ["agentview", "wrist"],
                    "frame_pattern": "{frame_index:06d}.png",
                    "encoded": encoded,
                },
            )
        ]
    )


def test_reviewed_manifest_profile_accepts_independent_import_candidate() -> None:
    profile = validate_reviewed_manifest(_manifest())
    assert profile.video_count == 1
    assert profile.phase_span_count == 1
    assert profile.required_views == ("agentview", "wrist")


def test_reviewed_manifest_profile_rejects_unverified_labels() -> None:
    with pytest.raises(ValueError, match="independently human verified"):
        validate_reviewed_manifest(_manifest(independent=False))


def test_reviewed_manifest_profile_rejects_non_candidate_manifest() -> None:
    with pytest.raises(ValueError, match="encoded=false"):
        validate_reviewed_manifest(_manifest(encoded=True))


def test_phase_bank_decoder_uses_reviewed_multi_view_metadata() -> None:
    decoder = build_phase_bank_decoder(_manifest(), output_size=224)
    assert isinstance(decoder, MultiViewImageSequenceFrameDecoder)
    assert decoder.view_names == ("agentview", "wrist")
    assert decoder.decoder.output_size == (224, 224)


def test_phase_bank_decoder_preserves_legacy_sequence_behavior() -> None:
    legacy = PhaseManifest(
        [
            VideoRecord(
                video_id="legacy",
                video_path="/tmp/legacy",
                num_frames=8,
                fps=20.0,
                instruction="move the object",
                phase_spans=(PhaseSpan("contact", 2, 5),),
            )
        ]
    )
    decoder = build_phase_bank_decoder(legacy, legacy_num_views=2)
    assert isinstance(decoder, ImageSequenceFrameDecoder)
    assert decoder.num_views == 2
