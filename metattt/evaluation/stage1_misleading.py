"""Auditable anti-causal video controls for the Stage 1 experience pool.

The first control is a temporal reversal of an independently phase-annotated
dual-view sequence.  Reversal preserves scene and object appearance while
inverting the direction of the observed dynamics.  It is therefore a useful
*candidate* misleading experience, but its Stage 1 role must still be assigned
by an independent, outcome-blind relevance reviewer.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def temporal_reverse_video_id(source_manifest_sha256: str, source_video_id: str) -> str:
    identity = (
        f"metattt.stage1.temporal_reverse.v1:{source_manifest_sha256}:{source_video_id}"
    )
    return f"derived-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:16]}"


def mirror_phase_spans(
    spans: Sequence[Mapping[str, Any]], num_frames: int
) -> list[dict[str, Any]]:
    """Mirror half-open phase spans into reversed-frame coordinates."""

    mirrored: list[dict[str, Any]] = []
    for index, raw in enumerate(spans):
        if not isinstance(raw, Mapping):
            raise ValueError(f"phase_spans[{index}] must be an object")
        start = raw.get("start_frame")
        end = raw.get("end_frame")
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or not 0 <= start < end <= num_frames
        ):
            raise ValueError(f"phase_spans[{index}] has an invalid half-open interval")
        row = dict(raw)
        row["start_frame"] = num_frames - end
        row["end_frame"] = num_frames - start
        metadata = dict(row.get("metadata", {}))
        metadata.update(
            {
                "temporal_transform": "reverse",
                "boundary_transform": "[start,end)->[N-end,N-start)",
                "phase_semantics": "source label retained; temporal dynamics reversed",
            }
        )
        row["metadata"] = metadata
        mirrored.append(row)
    mirrored.sort(key=lambda row: (int(row["start_frame"]), int(row["end_frame"])))
    return mirrored


def _safe_views(video: Mapping[str, Any]) -> tuple[str, ...]:
    metadata = video.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("video metadata must be an object")
    if metadata.get("decoder") != "multi_view_image_sequence":
        raise ValueError("temporal reversal currently requires multi-view image sequences")
    raw_views = metadata.get("required_views")
    if not isinstance(raw_views, list) or not raw_views:
        raise ValueError("multi-view video must declare required_views")
    views = tuple(raw_views)
    if len(set(views)) != len(views) or any(
        not isinstance(view, str) or not view or Path(view).name != view
        for view in views
    ):
        raise ValueError("required_views must contain unique safe directory names")
    return views


def _frame_name(pattern: str, frame_index: int) -> str:
    name = pattern.format(frame_index=frame_index)
    if Path(name).name != name or not name:
        raise ValueError("frame_pattern produced an unsafe filename")
    return name


def _link_or_copy(source: Path, destination: Path) -> str:
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def build_temporal_reverse_pool_manifest(
    source_manifest_path: str | Path,
    output_root: str | Path,
    *,
    source_video_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Materialize reversed dual-view sequences and a combined phase manifest.

    The output root is immutable: an existing path is always rejected.  The
    manifest contains every original source video plus the requested derived
    controls so Stage 1 selections can reference a single decoder-compatible
    bank.  Large RGB payloads use hard links when the filesystem permits it.
    """

    source_path = Path(source_manifest_path).resolve(strict=True)
    output = Path(output_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite Stage 1 video pool: {output}")
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or not isinstance(payload.get("videos"), list):
        raise ValueError("source phase manifest must contain a videos list")
    videos = payload["videos"]
    by_id = {
        video.get("video_id"): video
        for video in videos
        if isinstance(video, Mapping) and isinstance(video.get("video_id"), str)
    }
    if len(by_id) != len(videos):
        raise ValueError("source phase manifest has invalid or duplicate video IDs")
    requested = tuple(source_video_ids) if source_video_ids is not None else tuple(by_id)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("source_video_ids must be non-empty and unique")
    missing = sorted(set(requested) - set(by_id))
    if missing:
        raise KeyError(f"unknown source video IDs: {missing}")

    source_digest = sha256_file(source_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=str(output.parent))
    )
    derived_rows: list[dict[str, Any]] = []
    transfer_modes: set[str] = set()
    try:
        for source_id in requested:
            source = by_id[source_id]
            num_frames = source.get("num_frames")
            if not isinstance(num_frames, int) or isinstance(num_frames, bool) or num_frames < 1:
                raise ValueError(f"video {source_id!r} has invalid num_frames")
            metadata = source.get("metadata")
            assert isinstance(metadata, Mapping)
            views = _safe_views(source)
            pattern = metadata.get("frame_pattern")
            if not isinstance(pattern, str) or not pattern:
                raise ValueError(f"video {source_id!r} has no frame_pattern")
            source_root = Path(str(source.get("video_path"))).resolve(strict=True)
            derived_id = temporal_reverse_video_id(source_digest, source_id)
            derived_root = temporary / "episodes" / derived_id
            for view in views:
                source_view = source_root / view
                if not source_view.is_dir():
                    raise NotADirectoryError(source_view)
                destination_view = derived_root / view
                destination_view.mkdir(parents=True)
                for destination_index in range(num_frames):
                    source_index = num_frames - 1 - destination_index
                    source_frame = source_view / _frame_name(pattern, source_index)
                    if not source_frame.is_file():
                        raise FileNotFoundError(source_frame)
                    destination_frame = destination_view / _frame_name(
                        pattern, destination_index
                    )
                    transfer_modes.add(_link_or_copy(source_frame, destination_frame))

            derived = dict(source)
            derived["video_id"] = derived_id
            derived["video_path"] = str((output / "episodes" / derived_id).resolve())
            derived["phase_spans"] = mirror_phase_spans(
                source.get("phase_spans", ()), num_frames
            )
            derived_metadata = dict(metadata)
            derived_metadata["view_directories"] = {
                view: str((output / "episodes" / derived_id / view).resolve())
                for view in views
            }
            derived_metadata.update(
                {
                    "synthetic": True,
                    "synthetic_operation": "temporal_reverse_v1",
                    "source_video_id": source_id,
                    "source_phase_manifest_sha256": source_digest,
                    "frame_transform": "derived[i] = source[N - 1 - i]",
                    "causal_control": "anti_causal_temporal_direction",
                    "relevance_role_assigned": False,
                    "relevance_review_required": True,
                }
            )
            derived["metadata"] = derived_metadata
            derived_rows.append(derived)

        combined = {
            "schema_version": payload.get("schema_version", "metattt.phase_manifest.v1"),
            "stage1_derivation": {
                "schema_version": 1,
                "operation": "temporal_reverse_v1",
                "source_manifest": str(source_path),
                "source_manifest_sha256": source_digest,
                "source_video_ids": list(requested),
                "derived_video_ids": [row["video_id"] for row in derived_rows],
                "transfer_modes": sorted(transfer_modes),
                "role_claim": "candidate_only_pending_independent_relevance_review",
            },
            "videos": [dict(video) for video in videos] + derived_rows,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(combined, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        audit = {
            "schema_version": 1,
            "source_manifest_sha256": source_digest,
            "combined_video_count": len(combined["videos"]),
            "derived_video_count": len(derived_rows),
            "derived_video_ids": [row["video_id"] for row in derived_rows],
            "all_phase_spans_mirrored": True,
            "all_required_frames_present": True,
            "relevance_review_complete": False,
        }
        (temporary / "audit.json").write_text(
            json.dumps(audit, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {
        **audit,
        "output_root": str(output),
        "manifest_sha256": sha256_file(output / "manifest.json"),
    }
