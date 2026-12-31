import json

import pytest

from metattt.memory import PhaseManifest, PhaseSpan, VideoRecord


def _video_payload(video_id: str = "v1") -> dict:
    return {
        "video_id": video_id,
        "video_path": f"{video_id}.mp4",
        "num_frames": 20,
        "fps": 30.0,
        "instruction": "grasp the cup",
        "object_labels": ["cup"],
        "visual_embedding_id": f"{video_id}:visual",
        "semantic_embedding_id": f"{video_id}:semantic",
        "phases": {
            "contact": [
                {"start_frame": 4, "end_frame": 7, "confidence": 0.9},
                {"start_frame": 12, "end_frame": 15, "confidence": 0.8},
            ],
            "release": {"start_frame": 17, "end_frame": 19},
        },
    }


def test_json_loads_multiple_spans_for_one_phase(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"videos": [_video_payload()]}), encoding="utf-8")

    manifest = PhaseManifest.load(path)

    assert len(manifest) == 1
    contact = manifest["v1"].spans_for("contact")
    assert [(span.start_frame, span.end_frame) for span in contact] == [(4, 7), (12, 15)]
    assert contact[1].confidence == pytest.approx(0.8)
    assert manifest["v1"].visual_embedding_id == "v1:visual"
    assert manifest["v1"].semantic_embedding_id == "v1:semantic"


def test_jsonl_loader_ignores_blank_lines(tmp_path) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text(
        json.dumps(_video_payload("v1"))
        + "\n\n"
        + json.dumps(_video_payload("v2"))
        + "\n",
        encoding="utf-8",
    )

    manifest = PhaseManifest.load(path)

    assert [video.video_id for video in manifest] == ["v1", "v2"]


def test_manifest_rejects_duplicate_video_ids() -> None:
    video = VideoRecord(
        video_id="same",
        video_path="same.mp4",
        num_frames=10,
        fps=30.0,
        instruction="touch cup",
        phase_spans=(PhaseSpan("contact", 2, 4),),
    )

    with pytest.raises(ValueError, match="duplicate video_id"):
        PhaseManifest([video, video])


def test_video_rejects_span_past_frame_count() -> None:
    with pytest.raises(ValueError, match="past num_frames"):
        VideoRecord(
            video_id="bad",
            video_path="bad.mp4",
            num_frames=5,
            fps=30.0,
            instruction="touch cup",
            phase_spans=(PhaseSpan("contact", 3, 6),),
        )


def test_video_rejects_empty_embedding_identifier() -> None:
    with pytest.raises(ValueError, match="visual_embedding_id"):
        VideoRecord(
            video_id="bad-embedding",
            video_path="bad.mp4",
            num_frames=5,
            fps=30.0,
            instruction="touch cup",
            phase_spans=(PhaseSpan("contact", 1, 3),),
            visual_embedding_id="",
        )


@pytest.mark.parametrize("start,end", [(-1, 2), (2, 2), (3, 2)])
def test_phase_span_rejects_invalid_half_open_boundaries(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="start_frame < end_frame"):
        PhaseSpan("contact", start, end)
