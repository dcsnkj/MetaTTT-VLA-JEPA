from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from metattt.evaluation.stage1_misleading import (
    build_temporal_reverse_pool_manifest,
    mirror_phase_spans,
)
from metattt.memory import PhaseManifest


def _source_manifest(tmp_path: Path) -> Path:
    root = tmp_path / "source" / "episode"
    for view, offset in (("agentview", 0), ("wrist", 50)):
        directory = root / view
        directory.mkdir(parents=True)
        for index in range(6):
            Image.new("RGB", (2, 2), (offset + index, 0, 0)).save(
                directory / f"{index:06d}.png"
            )
    payload = {
        "schema_version": "metattt.phase_manifest.v1",
        "videos": [
            {
                "video_id": "source-one",
                "video_path": str(root),
                "num_frames": 6,
                "fps": 20.0,
                "instruction": "pick the bowl",
                "phase_spans": [
                    {"phase_name": "approach", "start_frame": 0, "end_frame": 2},
                    {"phase_name": "contact", "start_frame": 2, "end_frame": 4},
                    {"phase_name": "release", "start_frame": 4, "end_frame": 6},
                ],
                "metadata": {
                    "decoder": "multi_view_image_sequence",
                    "required_views": ["agentview", "wrist"],
                    "frame_pattern": "{frame_index:06d}.png",
                    "independent_human_verified": True,
                },
            }
        ],
    }
    path = tmp_path / "source" / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_half_open_spans_are_mirrored() -> None:
    rows = mirror_phase_spans(
        [{"phase_name": "contact", "start_frame": 2, "end_frame": 5}], 8
    )
    assert rows[0]["start_frame"] == 3
    assert rows[0]["end_frame"] == 6


def test_builds_real_dual_view_reversed_sequences_and_combined_manifest(
    tmp_path: Path,
) -> None:
    output = tmp_path / "derived"
    result = build_temporal_reverse_pool_manifest(_source_manifest(tmp_path), output)
    assert result["derived_video_count"] == 1
    manifest = PhaseManifest.load(output / "manifest.json")
    assert len(manifest) == 2
    derived = next(video for video in manifest if video.video_id != "source-one")
    assert derived.metadata["synthetic_operation"] == "temporal_reverse_v1"
    assert derived.metadata["relevance_review_required"] is True
    assert [(span.phase_name, span.start_frame, span.end_frame) for span in derived.phase_spans] == [
        ("release", 0, 2),
        ("contact", 2, 4),
        ("approach", 4, 6),
    ]
    with Image.open(Path(derived.video_path) / "agentview" / "000000.png") as image:
        assert image.getpixel((0, 0))[0] == 5
    with Image.open(Path(derived.video_path) / "wrist" / "000005.png") as image:
        assert image.getpixel((0, 0))[0] == 50


def test_output_is_immutable(tmp_path: Path) -> None:
    source = _source_manifest(tmp_path)
    output = tmp_path / "derived"
    build_temporal_reverse_pool_manifest(source, output)
    try:
        build_temporal_reverse_pool_manifest(source, output)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing output root must be rejected")
