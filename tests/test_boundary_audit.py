from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from metattt.evaluation.boundary_audit import (
    SCHEMA_VERSION,
    boundary_audit_to_dict,
    evaluate_boundary_audit,
)


def _write_capture(
    root: Path,
    name: str,
    phases: list[str],
    *,
    start_step: int = 0,
) -> tuple[str, str]:
    relative = f"captures/{name}.json"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": "libero_spatial",
        "task_id": 0,
        "init_state_id": 0,
        "steps": [
            {"step": start_step + index, "phase": phase}
            for index, phase in enumerate(phases)
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return relative, hashlib.sha256(path.read_bytes()).hexdigest()


def _episode(
    episode_id: str,
    capture_path: str,
    capture_sha256: str,
    segments: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "episode_id": episode_id,
        "suite": "libero_spatial",
        "task_id": 0,
        "init_state_id": 0,
        "capture_path": capture_path,
        "capture_sha256": capture_sha256,
        "evaluation_window": {
            "start_step": segments[0]["start_step"],
            "end_step": segments[-1]["end_step"],
        },
        "reference_segments": segments,
        "review_notes": "synthetic unit-test fixture",
    }


def _write_fixture(root: Path, episodes: list[dict[str, object]]) -> Path:
    path = root / "fixture.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "boundary_tolerance": 1,
                "provenance": {
                    "annotation_method": "manual_visual_review",
                    "independent_human_verified": False,
                },
                "episodes": episodes,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_evaluates_episodes_independently_without_cross_episode_boundary(
    tmp_path: Path,
) -> None:
    first_path, first_hash = _write_capture(tmp_path, "first", ["approach"] * 2)
    second_path, second_hash = _write_capture(tmp_path, "second", ["contact"] * 2)
    fixture = _write_fixture(
        tmp_path,
        [
            _episode(
                "first",
                first_path,
                first_hash,
                [{"phase": "approach", "start_step": 0, "end_step": 2}],
            ),
            _episode(
                "second",
                second_path,
                second_hash,
                [{"phase": "contact", "start_step": 0, "end_step": 2}],
            ),
        ],
    )

    audit = evaluate_boundary_audit(fixture, capture_root=tmp_path)

    assert audit.metrics.frame_accuracy == 1.0
    assert audit.metrics.predicted_boundaries == 0
    assert audit.metrics.reference_boundaries == 0
    assert audit.metrics.boundary_f1 == 1.0
    assert audit.evaluated_frames == 4


def test_aggregates_frame_class_and_transition_metrics(tmp_path: Path) -> None:
    capture_path, capture_hash = _write_capture(
        tmp_path,
        "shifted",
        ["approach", "pre_contact", "pre_contact", "contact"],
    )
    fixture = _write_fixture(
        tmp_path,
        [
            _episode(
                "shifted",
                capture_path,
                capture_hash,
                [
                    {"phase": "approach", "start_step": 0, "end_step": 2},
                    {"phase": "pre_contact", "start_step": 2, "end_step": 3},
                    {"phase": "contact", "start_step": 3, "end_step": 4},
                ],
            )
        ],
    )

    audit = evaluate_boundary_audit(fixture, capture_root=tmp_path, boundary_tolerance=0)
    result = boundary_audit_to_dict(audit)

    assert audit.metrics.frame_accuracy == 0.75
    assert audit.metrics.matched_boundaries == 1
    assert audit.metrics.predicted_boundaries == 2
    assert audit.metrics.reference_boundaries == 2
    assert audit.metrics.boundary_f1 == 0.5
    assert result["episodes"][0]["predicted_segments"][1] == {
        "phase_name": "pre_contact",
        "start_step": 1,
        "end_step": 3,
    }


def test_rejects_capture_hash_mismatch(tmp_path: Path) -> None:
    capture_path, _ = _write_capture(tmp_path, "changed", ["contact"])
    fixture = _write_fixture(
        tmp_path,
        [
            _episode(
                "changed",
                capture_path,
                "0" * 64,
                [{"phase": "contact", "start_step": 0, "end_step": 1}],
            )
        ],
    )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        evaluate_boundary_audit(fixture, capture_root=tmp_path)


def test_rejects_gapped_reference_segments(tmp_path: Path) -> None:
    capture_path, capture_hash = _write_capture(
        tmp_path, "gapped", ["approach", "contact", "contact"]
    )
    episode = _episode(
        "gapped",
        capture_path,
        capture_hash,
        [
            {"phase": "approach", "start_step": 0, "end_step": 1},
            {"phase": "contact", "start_step": 2, "end_step": 3},
        ],
    )
    fixture = _write_fixture(tmp_path, [episode])

    with pytest.raises(ValueError, match="contiguous"):
        evaluate_boundary_audit(fixture, capture_root=tmp_path)


def test_rejects_missing_capture_step(tmp_path: Path) -> None:
    capture_path, capture_hash = _write_capture(tmp_path, "missing", ["approach"])
    fixture = _write_fixture(
        tmp_path,
        [
            _episode(
                "missing",
                capture_path,
                capture_hash,
                [{"phase": "approach", "start_step": 0, "end_step": 2}],
            )
        ],
    )

    with pytest.raises(ValueError, match="missing evaluation steps"):
        evaluate_boundary_audit(fixture, capture_root=tmp_path)
