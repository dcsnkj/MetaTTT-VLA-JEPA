"""Convert a validated blind phase review into an M3 phase manifest candidate."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from metattt.evaluation.phase_review_annotations import (
    validate_blind_phase_review_annotations,
)
from metattt.memory import PhaseManifest, PhaseSpan, VideoRecord


PHASE_MANIFEST_SCHEMA_VERSION = "metattt.phase_manifest.v1"


@dataclass(frozen=True, slots=True)
class BlindPhaseManifestImport:
    bundle_id: str
    output_path: str
    video_count: int
    phase_span_count: int
    frame_count: int
    annotations_sha256: str
    manifest_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, *, name: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"{name} does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{name} is not valid JSON: {path}") from error
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _manifest_payload(manifest: PhaseManifest) -> dict[str, Any]:
    videos: list[dict[str, Any]] = []
    for video in manifest:
        videos.append(
            {
                "video_id": video.video_id,
                "video_path": video.video_path,
                "num_frames": video.num_frames,
                "fps": video.fps,
                "instruction": video.instruction,
                "source": video.source,
                "viewpoint": video.viewpoint,
                "object_labels": list(video.object_labels),
                "action_labels": list(video.action_labels),
                "quality_score": video.quality_score,
                "license_tag": video.license_tag,
                "metadata": dict(video.metadata),
                "phase_spans": [
                    {
                        "phase_name": span.phase_name,
                        "start_frame": span.start_frame,
                        "end_frame": span.end_frame,
                        "confidence": span.confidence,
                        "metadata": dict(span.metadata),
                    }
                    for span in video.phase_spans
                ],
            }
        )
    return {"schema_version": PHASE_MANIFEST_SCHEMA_VERSION, "videos": videos}


def _write_manifest_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as stream:
            temporary = stream.name
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        PhaseManifest.load(temporary)
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def build_phase_manifest_from_blind_review(
    bundle_dir: str | Path,
    annotations_path: str | Path,
    output_path: str | Path,
    *,
    primary_view: str = "agentview",
    nominal_fps: float = 20.0,
    phase_confidence: float = 0.5,
    quality_score: float = 0.5,
) -> BlindPhaseManifestImport:
    """Validate completed labels, then emit a non-encoded phase-bank candidate."""

    bundle_dir = Path(bundle_dir).resolve()
    annotations_path = Path(annotations_path).resolve()
    output_path = Path(output_path).resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite phase manifest: {output_path}")
    validation = validate_blind_phase_review_annotations(
        bundle_dir,
        annotations_path,
    )
    if not validation.approved_for_phase_bank_import:
        raise ValueError("completed review was not approved for phase-bank import")
    manifest_payload = _load_json(
        bundle_dir / "public" / "manifest.json",
        name="public manifest",
    )
    annotations = _load_json(annotations_path, name="completed annotations")
    provenance = annotations["provenance"]
    public_episodes = manifest_payload["episodes"]
    annotation_episodes = annotations["episodes"]

    records: list[VideoRecord] = []
    total_spans = 0
    for public_episode, annotation_episode in zip(
        public_episodes, annotation_episodes, strict=True
    ):
        blind_id = public_episode["blind_episode_id"]
        frame_count = public_episode["frame_count"]
        frames = public_episode["frames"]
        view_names = tuple(frames[0]["views"])
        if primary_view not in view_names:
            raise ValueError(f"primary view {primary_view!r} is absent from {blind_id}")
        view_directories = {
            view: str(
                (bundle_dir / "public" / Path(frames[0]["views"][view]).parent).resolve()
            )
            for view in view_names
        }
        episode_root = str(Path(view_directories[primary_view]).parent)
        phase_spans = tuple(
            PhaseSpan(
                phase_name=segment["phase"],
                start_frame=segment["start_step"],
                end_frame=segment["end_step"],
                confidence=phase_confidence,
                metadata={
                    "annotation_method": provenance["annotation_method"],
                    "independent_human_verified": True,
                    "paper_use_status": "review_complete",
                    "confidence_is_placeholder": True,
                },
            )
            for segment in annotation_episode["reference_segments"]
        )
        total_spans += len(phase_spans)
        records.append(
            VideoRecord(
                video_id=blind_id,
                video_path=episode_root,
                num_frames=frame_count,
                fps=nominal_fps,
                instruction=public_episode["instruction"],
                phase_spans=phase_spans,
                source="robot_history",
                viewpoint="multi_view",
                quality_score=quality_score,
                license_tag="local_research_only",
                metadata={
                    "bundle_id": validation.bundle_id,
                    "annotations_sha256": validation.annotations_sha256,
                    "independent_human_verified": True,
                    "paper_use_status": "review_complete",
                    "review_notes": annotation_episode["review_notes"],
                    "frame_pattern": "{frame_index:06d}.png",
                    "decoder": "multi_view_image_sequence",
                    "primary_view": primary_view,
                    "required_views": list(view_names),
                    "view_directories": view_directories,
                    "nominal_fps_is_metadata_only": True,
                    "encoded": False,
                },
            )
        )

    manifest = PhaseManifest(records)
    _write_manifest_atomic(output_path, _manifest_payload(manifest))
    return BlindPhaseManifestImport(
        bundle_id=validation.bundle_id,
        output_path=str(output_path),
        video_count=len(records),
        phase_span_count=total_spans,
        frame_count=validation.frame_count,
        annotations_sha256=validation.annotations_sha256,
        manifest_sha256=_sha256(output_path),
    )
