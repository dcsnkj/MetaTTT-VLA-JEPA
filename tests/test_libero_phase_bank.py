import hashlib
import json

import numpy as np

from metattt.scripts.build_libero_phase_bank import (
    build_encoder_batches,
    build_manifest_from_boundary_audit,
)
from metattt.data import PhaseWindowConfig


def _write_frame(path, value: int) -> None:
    from PIL import Image

    Image.fromarray(np.full((4, 4, 3), value, dtype=np.uint8)).save(path)


def test_build_manifest_uses_reviewed_spans_and_real_frame_masks(tmp_path) -> None:
    episode_dir = tmp_path / "capture"
    frames_dir = episode_dir / "frames"
    frames_dir.mkdir(parents=True)
    steps = []
    for index in range(8):
        _write_frame(frames_dir / f"step_{index:04d}.png", index)
        phase = "approach" if index < 4 else "contact"
        steps.append(
            {
                "step": index,
                "phase": phase,
                "frame_file": f"frames/step_{index:04d}.png",
            }
        )
    capture = {
        "capture": {"frame_count": 8},
        "suite": "libero_spatial",
        "task_id": 0,
        "init_state_id": 0,
        "instruction": "pick up the coffee mug and place it",
        "target_object": "coffee_mug_1",
        "steps": steps,
    }
    capture_path = episode_dir / "capture.json"
    capture_path.write_text(json.dumps(capture), encoding="utf-8")
    capture_sha = hashlib.sha256(capture_path.read_bytes()).hexdigest()
    fixture = {
        "schema_version": "metattt.boundary_audit.v1",
        "boundary_tolerance": 1,
        "provenance": {
            "annotation_method": "manual_visual_review",
            "independent_human_verified": False,
            "paper_use_status": "engineering_only",
        },
        "episodes": [
            {
                "episode_id": "episode-1",
                "suite": "libero_spatial",
                "task_id": 0,
                "init_state_id": 0,
                "capture_path": "capture/capture.json",
                "capture_sha256": capture_sha,
                "evaluation_window": {"start_step": 2, "end_step": 6},
                "reference_segments": [
                    {"phase": "approach", "start_step": 2, "end_step": 4},
                    {"phase": "contact", "start_step": 4, "end_step": 6},
                ],
            }
        ],
    }
    fixture_path = tmp_path / "audit.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")

    manifest, audit = build_manifest_from_boundary_audit(
        fixture_path,
        capture_root=tmp_path,
        phase_confidence=0.6,
        quality_score=0.4,
    )
    batches, windows = build_encoder_batches(
        manifest,
        PhaseWindowConfig(8, 2, 2),
    )

    video = manifest["episode-1"]
    assert audit.episode_count == 1
    assert video.object_labels == ("coffee_mug",)
    assert video.action_labels == ("pick_up", "place")
    assert [span.phase_name for span in video.phase_spans] == ["approach", "contact"]
    assert all(span.confidence == 0.6 for span in video.phase_spans)
    assert len(batches) == len(windows) == 2
    assert batches[1].keys[0].phase_name == "contact"
    assert batches[1].video.shape == (1, 1, 8, 3, 4, 4)
    assert batches[1].phase_frame_mask.tolist() == [
        [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    ]
