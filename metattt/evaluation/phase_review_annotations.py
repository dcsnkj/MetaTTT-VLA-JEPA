"""Validate completed annotations before a blind review can enter a phase bank."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping

from metattt.evaluation.phase_review_bundle import (
    ANNOTATION_SCHEMA_VERSION,
    PRIVATE_SCHEMA_VERSION,
    PUBLIC_SCHEMA_VERSION,
)


@dataclass(frozen=True, slots=True)
class BlindPhaseAnnotationValidation:
    bundle_id: str
    episode_count: int
    frame_count: int
    segment_count: int
    image_count: int
    annotations_sha256: str
    approved_for_phase_bank_import: bool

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


def _mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _string(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _integer(value: Any, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return value


def _list(value: Any, *, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def _safe_public_file(public_root: Path, relative_path: Any, *, name: str) -> Path:
    value = _string(relative_path, name=name)
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{name} must be a safe relative path")
    root = public_root.resolve()
    candidate = (root / relative).resolve()
    if root not in candidate.parents or not candidate.is_file():
        raise ValueError(f"{name} does not resolve to a public file")
    return candidate


def _validate_provenance(value: Any) -> None:
    provenance = _mapping(value, name="annotations.provenance")
    if provenance.get("annotation_method") != "independent_manual_visual_review":
        raise ValueError("annotation_method must be independent_manual_visual_review")
    _string(provenance.get("annotator"), name="provenance.annotator")
    annotation_date = _string(
        provenance.get("annotation_date"), name="provenance.annotation_date"
    )
    try:
        date.fromisoformat(annotation_date)
    except ValueError as error:
        raise ValueError("annotation_date must be an ISO date (YYYY-MM-DD)") from error
    if provenance.get("independent_human_verified") is not True:
        raise ValueError("independent_human_verified must be true")
    if provenance.get("source_oracle_seen_before_annotation") is not False:
        raise ValueError("source_oracle_seen_before_annotation must be false")
    if provenance.get("source_diagnostics_seen_before_annotation") is not False:
        raise ValueError("source_diagnostics_seen_before_annotation must be false")
    if provenance.get("paper_use_status") != "review_complete":
        raise ValueError("paper_use_status must be review_complete")


def _validate_segments(
    values: Any,
    *,
    episode_index: int,
    start_step: int,
    end_step: int,
    allowed_phases: frozenset[str],
) -> int:
    segments = _list(
        values, name=f"annotations.episodes[{episode_index}].reference_segments"
    )
    if not segments:
        raise ValueError("reference_segments must be non-empty after review")
    expected_start = start_step
    for segment_index, raw_segment in enumerate(segments):
        name = f"annotations.episodes[{episode_index}].reference_segments[{segment_index}]"
        segment = _mapping(raw_segment, name=name)
        if set(segment) != {"phase", "start_step", "end_step"}:
            raise ValueError(f"{name} must contain exactly phase/start_step/end_step")
        phase = _string(segment.get("phase"), name=f"{name}.phase")
        if phase not in allowed_phases:
            raise ValueError(f"{name}.phase is not an allowed phase: {phase!r}")
        segment_start = _integer(segment.get("start_step"), name=f"{name}.start_step")
        segment_end = _integer(segment.get("end_step"), name=f"{name}.end_step")
        if segment_start != expected_start:
            raise ValueError("reference_segments must be contiguous without gaps or overlaps")
        if segment_end <= segment_start or segment_end > end_step:
            raise ValueError(f"{name} has an invalid half-open interval")
        expected_start = segment_end
    if expected_start != end_step:
        raise ValueError("reference_segments must exactly cover the evaluation window")
    return len(segments)


def validate_blind_phase_review_annotations(
    bundle_dir: str | Path,
    annotations_path: str | Path,
) -> BlindPhaseAnnotationValidation:
    """Apply the hard integrity/provenance gate for completed manual labels."""

    bundle_dir = Path(bundle_dir).resolve()
    public_root = bundle_dir / "public"
    manifest_path = public_root / "manifest.json"
    template_path = public_root / "annotation_template.json"
    private_path = bundle_dir / "private_mapping.json"
    annotations_path = Path(annotations_path).resolve()
    manifest = _load_json(manifest_path, name="public manifest")
    template = _load_json(template_path, name="annotation template")
    private = _load_json(private_path, name="private mapping")
    annotations = _load_json(annotations_path, name="completed annotations")

    if manifest.get("schema_version") != PUBLIC_SCHEMA_VERSION:
        raise ValueError("unexpected public manifest schema_version")
    if template.get("schema_version") != ANNOTATION_SCHEMA_VERSION:
        raise ValueError("unexpected annotation template schema_version")
    if private.get("schema_version") != PRIVATE_SCHEMA_VERSION:
        raise ValueError("unexpected private mapping schema_version")
    if annotations.get("schema_version") != ANNOTATION_SCHEMA_VERSION:
        raise ValueError("unexpected completed annotation schema_version")

    bundle_id = _string(manifest.get("bundle_id"), name="manifest.bundle_id")
    for name, value in (
        ("template.bundle_id", template.get("bundle_id")),
        ("private.bundle_id", private.get("bundle_id")),
        ("annotations.bundle_id", annotations.get("bundle_id")),
    ):
        if value != bundle_id:
            raise ValueError(f"{name} does not match the public manifest")
    if _sha256(manifest_path) != private.get("public_manifest_sha256"):
        raise ValueError("public manifest SHA-256 does not match private mapping")
    if _sha256(template_path) != private.get("annotation_template_sha256"):
        raise ValueError("blank annotation template SHA-256 does not match private mapping")

    manifest_phases = _list(
        manifest.get("allowed_phase_names"), name="manifest.allowed_phase_names"
    )
    if annotations.get("allowed_phase_names") != manifest_phases:
        raise ValueError("completed annotation allowed phases differ from manifest")
    allowed_phases = frozenset(
        _string(value, name="manifest.allowed_phase_names[]") for value in manifest_phases
    )
    _validate_provenance(annotations.get("provenance"))

    manifest_episodes = _list(manifest.get("episodes"), name="manifest.episodes")
    annotation_episodes = _list(
        annotations.get("episodes"), name="annotations.episodes"
    )
    if len(annotation_episodes) != len(manifest_episodes):
        raise ValueError("completed annotations must contain every manifest episode")

    total_frames = 0
    total_segments = 0
    image_count = 0
    seen_ids: set[str] = set()
    for episode_index, (raw_manifest, raw_annotation) in enumerate(
        zip(manifest_episodes, annotation_episodes, strict=True)
    ):
        manifest_episode = _mapping(
            raw_manifest, name=f"manifest.episodes[{episode_index}]"
        )
        annotation_episode = _mapping(
            raw_annotation, name=f"annotations.episodes[{episode_index}]"
        )
        blind_id = _string(
            manifest_episode.get("blind_episode_id"),
            name=f"manifest.episodes[{episode_index}].blind_episode_id",
        )
        if blind_id in seen_ids:
            raise ValueError(f"duplicate manifest blind_episode_id: {blind_id}")
        seen_ids.add(blind_id)
        if annotation_episode.get("blind_episode_id") != blind_id:
            raise ValueError("completed annotation episode order/identity differs from manifest")
        frame_count = _integer(
            manifest_episode.get("frame_count"),
            name=f"manifest.episodes[{episode_index}].frame_count",
        )
        frames = _list(
            manifest_episode.get("frames"),
            name=f"manifest.episodes[{episode_index}].frames",
        )
        if frame_count <= 0 or len(frames) != frame_count:
            raise ValueError(f"manifest frame_count is invalid for {blind_id}")
        window = _mapping(
            annotation_episode.get("evaluation_window"),
            name=f"annotations.episodes[{episode_index}].evaluation_window",
        )
        if window != {"start_step": 0, "end_step": frame_count}:
            raise ValueError("evaluation_window must cover every manifest frame")
        notes = annotation_episode.get("review_notes")
        if not isinstance(notes, str):
            raise ValueError("review_notes must be a string")
        total_segments += _validate_segments(
            annotation_episode.get("reference_segments"),
            episode_index=episode_index,
            start_step=0,
            end_step=frame_count,
            allowed_phases=allowed_phases,
        )

        for expected_step, raw_frame in enumerate(frames):
            frame = _mapping(raw_frame, name=f"{blind_id}.frames[{expected_step}]")
            if frame.get("step") != expected_step:
                raise ValueError(f"manifest frames are not contiguous for {blind_id}")
            views = _mapping(frame.get("views"), name=f"{blind_id}.frames[].views")
            hashes = _mapping(frame.get("sha256"), name=f"{blind_id}.frames[].sha256")
            if set(views) != set(hashes) or not views:
                raise ValueError(f"manifest view/hash keys differ for {blind_id}")
            for view, relative_path in views.items():
                image_path = _safe_public_file(
                    public_root,
                    relative_path,
                    name=f"{blind_id}.frames[{expected_step}].views.{view}",
                )
                if _sha256(image_path) != hashes[view]:
                    raise ValueError(f"public image SHA-256 mismatch: {relative_path}")
                image_count += 1
        total_frames += frame_count

    if manifest.get("episode_count") != len(manifest_episodes):
        raise ValueError("manifest episode_count does not match episodes")
    if manifest.get("frame_count") != total_frames:
        raise ValueError("manifest frame_count does not match episode frames")

    return BlindPhaseAnnotationValidation(
        bundle_id=bundle_id,
        episode_count=len(manifest_episodes),
        frame_count=total_frames,
        segment_count=total_segments,
        image_count=image_count,
        annotations_sha256=_sha256(annotations_path),
        approved_for_phase_bank_import=True,
    )
