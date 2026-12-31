"""Blind, independent relevance review for Stage 1 source-video roles."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from metattt.evaluation.stage1_misleading import sha256_file
from metattt.evaluation.stage1_shifts import (
    canonical_shift_catalog_sha256,
    validate_stage1_shift_catalog,
)


ROLES = ("relevant", "irrelevant", "misleading")


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _candidate_id(source_digest: str, video_id: str) -> str:
    value = f"metattt.stage1.relevance-review.v1:{source_digest}:{video_id}"
    return f"candidate-{hashlib.sha256(value.encode('utf-8')).hexdigest()[:16]}"


def _sequence_sha256(directory: Path, pattern: str, count: int) -> str:
    digest = hashlib.sha256()
    for index in range(count):
        filename = pattern.format(frame_index=index)
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        digest.update(filename.encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def _link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def build_stage1_relevance_review_bundle(
    phase_manifest_path: str | Path,
    shift_catalog_path: str | Path,
    output_root: str | Path,
    *,
    validation_video_ids_by_shift: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Create an opaque, no-role public bundle plus a private ID mapping."""

    phase_path = Path(phase_manifest_path).resolve(strict=True)
    shift_path = Path(shift_catalog_path).resolve(strict=True)
    output = Path(output_root).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite relevance review bundle: {output}")
    phase_payload = json.loads(phase_path.read_text(encoding="utf-8"))
    shift_payload = json.loads(shift_path.read_text(encoding="utf-8"))
    shift_violations = validate_stage1_shift_catalog(shift_payload)
    if shift_violations:
        raise ValueError("invalid shift catalog: " + "; ".join(shift_violations))
    if not isinstance(phase_payload, Mapping) or not isinstance(
        phase_payload.get("videos"), list
    ):
        raise ValueError("phase manifest must contain videos")
    shift_ids = tuple(str(row["shift_id"]) for row in shift_payload["shifts"])
    if set(validation_video_ids_by_shift) != set(shift_ids):
        raise ValueError("validation mapping must cover exactly the frozen shifts")
    all_validation = {
        video_id
        for values in validation_video_ids_by_shift.values()
        for video_id in values
    }
    phase_digest = sha256_file(phase_path)
    shift_digest = canonical_shift_catalog_sha256(shift_payload)
    bundle_id = f"stage1-relevance-review-{phase_digest[:8]}-{shift_digest[:8]}"
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=str(output.parent))
    )
    public_root = temporary / "public"
    public_root.mkdir(parents=True)
    public_candidates: list[dict[str, Any]] = []
    mapping: dict[str, str] = {}
    try:
        known_ids = {
            row.get("video_id")
            for row in phase_payload["videos"]
            if isinstance(row, Mapping)
        }
        missing_validation = sorted(all_validation - known_ids)
        if missing_validation:
            raise KeyError(f"unknown validation videos: {missing_validation}")
        for video in phase_payload["videos"]:
            if not isinstance(video, Mapping):
                raise ValueError("phase manifest videos must be objects")
            video_id = video.get("video_id")
            if not isinstance(video_id, str) or not video_id:
                raise ValueError("phase manifest video_id must be non-empty")
            if video_id in all_validation:
                continue
            metadata = video.get("metadata")
            if not isinstance(metadata, Mapping) or metadata.get("decoder") != "multi_view_image_sequence":
                raise ValueError("relevance review requires uniform multi-view sequences")
            views = metadata.get("required_views")
            pattern = metadata.get("frame_pattern")
            num_frames = video.get("num_frames")
            if (
                not isinstance(views, list)
                or not views
                or not isinstance(pattern, str)
                or not pattern
                or not isinstance(num_frames, int)
                or isinstance(num_frames, bool)
                or num_frames < 1
            ):
                raise ValueError(f"video {video_id!r} has incomplete sequence metadata")
            blind_id = _candidate_id(phase_digest, video_id)
            mapping[blind_id] = video_id
            source_root = Path(str(video.get("video_path"))).resolve(strict=True)
            public_video_root = public_root / "candidates" / blind_id
            view_hashes: dict[str, str] = {}
            for view in views:
                if not isinstance(view, str) or not view or Path(view).name != view:
                    raise ValueError("required_views contains an unsafe name")
                source_view = source_root / view
                destination_view = public_video_root / view
                destination_view.mkdir(parents=True)
                for index in range(num_frames):
                    filename = pattern.format(frame_index=index)
                    if Path(filename).name != filename:
                        raise ValueError("frame_pattern produced an unsafe path")
                    source_frame = source_view / filename
                    if not source_frame.is_file():
                        raise FileNotFoundError(source_frame)
                    _link_or_copy(source_frame, destination_view / filename)
                view_hashes[str(view)] = _sequence_sha256(
                    destination_view, pattern, num_frames
                )
            public_candidates.append(
                {
                    "candidate_id": blind_id,
                    "instruction": video.get("instruction"),
                    "num_frames": num_frames,
                    "fps": video.get("fps"),
                    "required_views": list(views),
                    "frame_pattern": pattern,
                    "relative_path": f"candidates/{blind_id}",
                    "view_sequence_sha256": view_hashes,
                }
            )

        public_manifest = {
            "schema_version": 1,
            "bundle_id": bundle_id,
            "review_task": "shift_specific_source_video_relevance",
            "role_definitions": {
                "relevant": "Causally useful experience for adaptation under the named shift.",
                "irrelevant": "Does not provide useful task/capability evidence for the named shift.",
                "misleading": "Superficially similar but its dynamics, geometry, or temporal direction would encourage an incompatible update.",
            },
            "review_instructions": [
                "Judge each candidate independently for every shift.",
                "Use only this public bundle; do not inspect private mappings or Stage 1 outcomes.",
                "Assign exactly one role, a within-role rank starting at 1, and a concrete rationale.",
                "Do not infer a proposed role from candidate identifiers; identifiers are opaque.",
            ],
            "shifts": [
                {
                    key: row[key]
                    for key in (
                        "shift_id",
                        "family",
                        "description",
                        "causal_hypothesis",
                        "application_rule",
                    )
                }
                for row in shift_payload["shifts"]
            ],
            "candidates": sorted(public_candidates, key=lambda row: row["candidate_id"]),
        }
        manifest_path = public_root / "manifest.json"
        manifest_path.write_text(
            json.dumps(public_manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        public_digest = sha256_file(manifest_path)
        template = {
            "schema_version": 1,
            "bundle_id": bundle_id,
            "public_manifest_sha256": public_digest,
            "review_status": "not_started",
            "provenance": {
                "reviewer_id": "",
                "reviewed_at": "",
                "reviewer_is_not_pool_builder": None,
                "reviewer_did_not_view_stage1_outcomes": None,
                "reviewer_used_only_public_bundle": None,
                "reviewer_was_not_shown_proposed_roles": None,
            },
            "labels": [
                {
                    "shift_id": shift_id,
                    "candidate_id": candidate["candidate_id"],
                    "role": "",
                    "rank": None,
                    "rationale": "",
                }
                for shift_id in shift_ids
                for candidate in public_manifest["candidates"]
            ],
        }
        (public_root / "annotation_template.json").write_text(
            json.dumps(template, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        private_mapping = {
            "schema_version": 1,
            "bundle_id": bundle_id,
            "public_manifest_sha256": public_digest,
            "source_phase_manifest": str(phase_path),
            "source_phase_manifest_sha256": phase_digest,
            "shift_catalog": str(shift_path),
            "shift_catalog_sha256": shift_digest,
            "candidate_to_video_id": mapping,
            "validation_video_ids_by_shift": {
                key: list(value) for key, value in validation_video_ids_by_shift.items()
            },
        }
        (temporary / "private_mapping.json").write_text(
            json.dumps(private_mapping, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {
        "bundle_id": bundle_id,
        "candidate_count": len(mapping),
        "shift_count": len(shift_ids),
        "label_count": len(mapping) * len(shift_ids),
        "public_manifest_sha256": public_digest,
        "annotation_template_sha256": sha256_file(
            output / "public" / "annotation_template.json"
        ),
        "private_mapping_sha256": sha256_file(output / "private_mapping.json"),
    }


def validate_stage1_relevance_review(
    bundle_root: str | Path, completed_annotations_path: str | Path
) -> dict[str, Any]:
    root = Path(bundle_root).resolve(strict=True)
    completed_path = Path(completed_annotations_path).resolve(strict=True)
    public = json.loads((root / "public" / "manifest.json").read_text(encoding="utf-8"))
    private = json.loads((root / "private_mapping.json").read_text(encoding="utf-8"))
    completed = json.loads(completed_path.read_text(encoding="utf-8"))
    violations: list[str] = []
    public_digest = sha256_file(root / "public" / "manifest.json")
    for name, value, expected in (
        ("bundle_id", completed.get("bundle_id"), public.get("bundle_id")),
        ("public_manifest_sha256", completed.get("public_manifest_sha256"), public_digest),
    ):
        if value != expected:
            violations.append(f"annotations: {name} mismatch")
    if private.get("public_manifest_sha256") != public_digest:
        violations.append("private mapping: public manifest digest mismatch")
    if completed.get("review_status") != "complete":
        violations.append("annotations: review_status must be 'complete'")
    provenance = completed.get("provenance")
    if not isinstance(provenance, Mapping):
        violations.append("annotations: provenance must be an object")
        provenance = {}
    if not isinstance(provenance.get("reviewer_id"), str) or not provenance.get("reviewer_id", "").strip():
        violations.append("annotations: reviewer_id must be non-empty")
    if not isinstance(provenance.get("reviewed_at"), str) or "T" not in provenance.get("reviewed_at", ""):
        violations.append("annotations: reviewed_at must be an ISO datetime")
    for field in (
        "reviewer_is_not_pool_builder",
        "reviewer_did_not_view_stage1_outcomes",
        "reviewer_used_only_public_bundle",
        "reviewer_was_not_shown_proposed_roles",
    ):
        if provenance.get(field) is not True:
            violations.append(f"annotations: {field} must be true")

    shift_ids = {row["shift_id"] for row in public.get("shifts", [])}
    candidate_ids = {row["candidate_id"] for row in public.get("candidates", [])}
    expected = {(shift_id, candidate_id) for shift_id in shift_ids for candidate_id in candidate_ids}
    observed: set[tuple[str, str]] = set()
    ranks: dict[tuple[str, str], set[int]] = {}
    labels = completed.get("labels")
    if not isinstance(labels, list):
        violations.append("annotations: labels must be a list")
        labels = []
    for index, row in enumerate(labels):
        prefix = f"annotations.labels[{index}]"
        if not isinstance(row, Mapping):
            violations.append(f"{prefix}: must be an object")
            continue
        key = (row.get("shift_id"), row.get("candidate_id"))
        if key not in expected:
            violations.append(f"{prefix}: unknown shift/candidate pair")
            continue
        if key in observed:
            violations.append(f"{prefix}: duplicate shift/candidate pair")
        observed.add(key)
        role = row.get("role")
        rank = row.get("rank")
        if role not in ROLES:
            violations.append(f"{prefix}: role must be one of {ROLES}")
            continue
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
            violations.append(f"{prefix}: rank must be a positive integer")
            continue
        rank_key = (str(row.get("shift_id")), str(role))
        if rank in ranks.setdefault(rank_key, set()):
            violations.append(f"{prefix}: duplicate within-role rank")
        ranks[rank_key].add(rank)
        if not isinstance(row.get("rationale"), str) or not row.get("rationale", "").strip():
            violations.append(f"{prefix}: rationale must be non-empty")
    missing = expected - observed
    if missing:
        violations.append(f"annotations: missing {len(missing)} shift/candidate labels")
    for key, values in ranks.items():
        if values and values != set(range(1, len(values) + 1)):
            violations.append(f"annotations: ranks for {key} must be contiguous from 1")
    return {
        "approved_for_pool_import": not violations,
        "bundle_id": public.get("bundle_id"),
        "reviewer_id": provenance.get("reviewer_id"),
        "candidate_count": len(candidate_ids),
        "shift_count": len(shift_ids),
        "expected_label_count": len(expected),
        "observed_label_count": len(observed),
        "annotations_sha256": sha256_file(completed_path),
        "violations": violations,
    }


def import_stage1_relevance_review(
    bundle_root: str | Path,
    completed_annotations_path: str | Path,
    output_pool_manifest: str | Path,
    *,
    pool_id: str,
) -> dict[str, Any]:
    """Import only a complete independent blind review into a frozen pool."""

    audit = validate_stage1_relevance_review(bundle_root, completed_annotations_path)
    if not audit["approved_for_pool_import"]:
        raise ValueError("relevance review is not importable: " + "; ".join(audit["violations"]))
    root = Path(bundle_root).resolve(strict=True)
    completed_path = Path(completed_annotations_path).resolve(strict=True)
    output = Path(output_pool_manifest).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite Stage 1 pool manifest: {output}")
    private = json.loads((root / "private_mapping.json").read_text(encoding="utf-8"))
    completed = json.loads(completed_path.read_text(encoding="utf-8"))
    mapping = private["candidate_to_video_id"]
    reviewer_id = completed["provenance"]["reviewer_id"]
    pool = {
        "schema_version": 1,
        "pool_id": pool_id,
        "source_phase_manifest_sha256": private["source_phase_manifest_sha256"],
        "source_phase_manifest_path": private["source_phase_manifest"],
        "shift_catalog_sha256": private["shift_catalog_sha256"],
        "selection_provenance": "preregistered_outcome_blind",
        "post_selected": False,
        "paper_statistics_eligible": True,
        "validation_video_ids_by_shift": private["validation_video_ids_by_shift"],
        "relevance_review": {
            **completed["provenance"],
            "bundle_id": private["bundle_id"],
            "public_manifest_sha256": private["public_manifest_sha256"],
            "annotations_sha256": sha256_file(completed_path),
            "independent_blind_review": True,
        },
        "labels": [
            {
                "shift_id": row["shift_id"],
                "video_id": mapping[row["candidate_id"]],
                "role": row["role"],
                "rank": row["rank"],
                "rationale": row["rationale"],
                "label_source": "independent_blind_relevance_review",
                "reviewer_id": reviewer_id,
                "outcome_blind": True,
            }
            for row in completed["labels"]
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(pool, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    return {
        **audit,
        "pool_manifest": str(output),
        "pool_manifest_sha256": _canonical_sha256(pool),
        "pool_file_sha256": sha256_file(output),
    }
