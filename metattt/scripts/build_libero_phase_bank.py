"""Build a small real-frame LIBERO phase bank with frozen V-JEPA2 weights.

This command is an engineering/data-path smoke. The bundled boundary labels
are preliminary and not independently human verified, so its retrieval
metrics must not be presented as policy benefit or retrieval generalization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from metattt.data import (
    ImageSequenceFrameDecoder,
    PhaseSelection,
    PhaseVideoCollator,
    PhaseVideoDataset,
    PhaseWindowConfig,
)
from metattt.evaluation import (
    BoundaryAudit,
    RetrievalGroundTruth,
    evaluate_boundary_audit,
    evaluate_retrieval,
)
from metattt.memory import (
    PhaseEmbeddingEntry,
    PhaseEmbeddingIndex,
    PhaseEncoderBatch,
    PhaseManifest,
    PhaseRetrievalConfig,
    PhaseRetrievalQuery,
    PhaseSpan,
    VJEPA2PhaseEncoder,
    VideoRecord,
    collate_phase_encoder_batch,
    encode_phase_batches,
    load_phase_embedding_cache,
    phase_visual_entries_fingerprint,
    save_phase_embedding_cache,
    save_phase_retrieval_results,
)


SCHEMA_VERSION = "metattt.libero_real_phase_bank_smoke.v1"
DEFAULT_WEIGHTS_REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"


def _read_json(path: Path, *, name: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"{name} does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{name} is not valid JSON: {path}") from error
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must contain a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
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
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _object_labels(target_object: str) -> tuple[str, ...]:
    base = re.sub(r"_\d+$", "", target_object.strip().casefold())
    if not base:
        raise ValueError("capture target_object must be a non-empty string")
    return (base,)


def _action_labels(instruction: str) -> tuple[str, ...]:
    normalized = " ".join(instruction.casefold().split())
    labels = []
    for phrase, label in (
        ("pick up", "pick_up"),
        ("place", "place"),
        ("put", "place"),
        ("open", "open"),
        ("close", "close"),
        ("turn on", "turn_on"),
        ("turn off", "turn_off"),
    ):
        if phrase in normalized and label not in labels:
            labels.append(label)
    return tuple(labels or ("manipulation",))


def _validated_capture(
    capture_path: Path,
    *,
    suite: str,
    task_id: int,
    init_state_id: int,
) -> tuple[Mapping[str, Any], int, Path]:
    capture = _read_json(capture_path, name="LIBERO capture")
    for name, expected in (
        ("suite", suite),
        ("task_id", task_id),
        ("init_state_id", init_state_id),
    ):
        if capture.get(name) != expected:
            raise ValueError(f"capture {name} does not match boundary audit")
    capture_metadata = capture.get("capture")
    if not isinstance(capture_metadata, Mapping):
        raise ValueError("capture.capture must be an object")
    frame_count = capture_metadata.get("frame_count")
    steps = capture.get("steps")
    if (
        not isinstance(frame_count, int)
        or isinstance(frame_count, bool)
        or frame_count <= 0
        or not isinstance(steps, list)
        or len(steps) != frame_count
    ):
        raise ValueError("capture frame_count must match its non-empty steps list")
    frames_directory = capture_path.parent / "frames"
    for frame_index, raw_step in enumerate(steps):
        if not isinstance(raw_step, Mapping) or raw_step.get("step") != frame_index:
            raise ValueError("capture steps must be contiguous from zero")
        frame_file = raw_step.get("frame_file")
        expected_file = f"frames/step_{frame_index:04d}.png"
        if frame_file != expected_file:
            raise ValueError(
                f"capture frame_file must be {expected_file!r}, got {frame_file!r}"
            )
        if not (capture_path.parent / expected_file).is_file():
            raise ValueError(f"capture frame is missing: {expected_file}")
    return capture, frame_count, frames_directory.resolve()


def build_manifest_from_boundary_audit(
    fixture_path: str | Path,
    *,
    capture_root: str | Path,
    phase_confidence: float = 0.5,
    quality_score: float = 0.5,
    nominal_fps: float = 20.0,
) -> tuple[PhaseManifest, BoundaryAudit]:
    """Validate capture hashes and turn reviewed intervals into a phase bank."""

    audit = evaluate_boundary_audit(fixture_path, capture_root=capture_root)
    capture_root = Path(capture_root).resolve()
    records = []
    for episode in audit.episodes:
        capture_path = (capture_root / episode.capture_path).resolve()
        if capture_path != capture_root and capture_root not in capture_path.parents:
            raise ValueError("capture path escapes capture_root")
        capture, frame_count, frames_directory = _validated_capture(
            capture_path,
            suite=episode.suite,
            task_id=episode.task_id,
            init_state_id=episode.init_state_id,
        )
        instruction = capture.get("instruction")
        target_object = capture.get("target_object")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("capture instruction must be a non-empty string")
        if not isinstance(target_object, str) or not target_object.strip():
            raise ValueError("capture target_object must be a non-empty string")
        scene_id = f"{episode.suite}:{episode.task_id}:{episode.init_state_id}"
        phase_spans = tuple(
            PhaseSpan(
                phase_name=segment.phase_name,
                start_frame=segment.start_step,
                end_frame=segment.end_step,
                confidence=phase_confidence,
                metadata={
                    "annotation_method": audit.provenance.get("annotation_method"),
                    "independent_human_verified": audit.provenance.get(
                        "independent_human_verified"
                    ),
                    "paper_use_status": audit.provenance.get("paper_use_status"),
                    "domain_labels": ["libero", "simulator"],
                    "label_scope": "transition_window_only",
                },
            )
            for segment in episode.reference_segments
        )
        records.append(
            VideoRecord(
                video_id=episode.episode_id,
                video_path=str(frames_directory),
                num_frames=frame_count,
                fps=nominal_fps,
                instruction=instruction,
                phase_spans=phase_spans,
                source="robot_history",
                viewpoint="third_person",
                object_labels=_object_labels(target_object),
                action_labels=_action_labels(instruction),
                quality_score=quality_score,
                license_tag="local_research_only",
                metadata={
                    "scene_id": scene_id,
                    "suite": episode.suite,
                    "task_id": episode.task_id,
                    "init_state_id": episode.init_state_id,
                    "target_object": target_object,
                    "capture_path": episode.capture_path,
                    "capture_sha256": episode.capture_sha256,
                    "boundary_fixture_sha256": _sha256(Path(fixture_path)),
                    "independent_human_verified": audit.provenance.get(
                        "independent_human_verified"
                    ),
                    "paper_use_status": audit.provenance.get("paper_use_status"),
                    "frame_unit": "libero_environment_step",
                    "nominal_fps_is_metadata_only": True,
                },
            )
        )
    return PhaseManifest(records), audit


def phase_manifest_to_dict(manifest: PhaseManifest) -> dict[str, Any]:
    videos = []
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
    return {"schema_version": "metattt.phase_manifest.v1", "videos": videos}


def build_encoder_batches(
    manifest: PhaseManifest,
    window_config: PhaseWindowConfig,
    *,
    decoder: Callable[[str, tuple[int, ...]], torch.Tensor] | None = None,
) -> tuple[tuple[PhaseEncoderBatch, ...], tuple[Mapping[str, Any], ...]]:
    """Build one phase-masked encoder batch per annotated phase occurrence.

    ``decoder`` is injectable so validated blind-review manifests can use a
    real multi-view decoder.  The default preserves the original single-view
    LIBERO smoke-bank path.
    """

    if decoder is None:
        decoder = ImageSequenceFrameDecoder(num_views=1)
    if not callable(decoder):
        raise TypeError("decoder must be callable")
    selections = []
    for video in manifest:
        phase_counts: dict[str, int] = {}
        for span in video.phase_spans:
            span_index = phase_counts.get(span.phase_name, 0)
            phase_counts[span.phase_name] = span_index + 1
            selections.append(PhaseSelection(video.video_id, span.phase_name, span_index))
    dataset = PhaseVideoDataset(
        manifest,
        selections,
        decoder,
        window_config,
    )
    batches = []
    windows = []
    for index in range(len(dataset)):
        experience = dataset[index]
        batches.append(collate_phase_encoder_batch([experience]))
        sampled = tuple(experience.metadata["sampled_original_frames"])
        mask = experience.phase_frame_mask.tolist()
        windows.append(
            {
                "video_id": experience.video_id,
                "phase_name": experience.phase_name,
                "span_index": experience.metadata["span_index"],
                "sampled_original_frames": list(sampled),
                "phase_frame_mask": mask,
                "target_original_frames": [
                    frame for frame, weight in zip(sampled, mask) if weight > 0
                ],
                "context_original_frames": [
                    frame for frame, weight in zip(sampled, mask) if weight == 0
                ],
            }
        )
    return tuple(batches), tuple(windows)


def _entry_query(
    entry: PhaseEmbeddingEntry,
    manifest: PhaseManifest,
    *,
    excluded_video_ids: Sequence[str] = (),
) -> PhaseRetrievalQuery:
    video = manifest[entry.video_id]
    return PhaseRetrievalQuery(
        phase_name=entry.phase_name,
        visual_embedding=entry.visual_embedding,
        object_labels=video.object_labels,
        action_labels=video.action_labels,
        domain_labels=("libero", "simulator"),
        excluded_video_ids=tuple(excluded_video_ids),
    )


def evaluate_exact_index(
    index: PhaseEmbeddingIndex,
) -> tuple[dict[str, Any], float]:
    self_predictions = []
    self_targets = []
    search_started = time.perf_counter()
    for entry in index.entries:
        self_predictions.append(
            index.search(
                _entry_query(entry, index.manifest),
                PhaseRetrievalConfig(top_k=1, diversity_fields=()),
            )
        )
        self_targets.append(
            RetrievalGroundTruth(
                relevant_video_ids=frozenset((entry.video_id,)),
                relevant_phase_spans=frozenset(
                    ((entry.video_id, entry.phase_name, entry.span_index),)
                ),
            )
        )
    self_metrics = evaluate_retrieval(self_predictions, self_targets, k=1)

    cross_predictions = []
    cross_targets = []
    for entry in index.entries:
        relevant_entries = tuple(
            candidate
            for candidate in index.entries
            if candidate.phase_name == entry.phase_name
            and candidate.video_id != entry.video_id
        )
        relevant_videos = frozenset(item.video_id for item in relevant_entries)
        if len(relevant_videos) < 2:
            continue
        cross_predictions.append(
            index.search(
                _entry_query(
                    entry,
                    index.manifest,
                    excluded_video_ids=(entry.video_id,),
                ),
                PhaseRetrievalConfig(top_k=2, diversity_fields=()),
            )
        )
        cross_targets.append(
            RetrievalGroundTruth(
                relevant_video_ids=relevant_videos,
                relevant_phase_spans=frozenset(
                    (item.video_id, item.phase_name, item.span_index)
                    for item in relevant_entries
                ),
            )
        )
    elapsed = time.perf_counter() - search_started
    result: dict[str, Any] = {
        "self_query_at_1": asdict(self_metrics),
        "self_query_definition": (
            "Each cached phase embedding queries the same bank and its own exact "
            "phase occurrence is relevant; this is a cache/index smoke, not generalization."
        ),
        "leave_one_video_out_query_count": len(cross_targets),
        "timed_search_query_count": len(self_targets) + len(cross_targets),
        "leave_one_video_out_definition": (
            "The query video is excluded and every other video with the same reviewed "
            "phase is marked relevant; this tests cross-video phase coverage only."
        ),
    }
    if cross_targets:
        result["leave_one_video_out_at_1"] = asdict(
            evaluate_retrieval(cross_predictions, cross_targets, k=1)
        )
        result["leave_one_video_out_at_2"] = asdict(
            evaluate_retrieval(cross_predictions, cross_targets, k=2)
        )
    return result, elapsed


def _selected_window_summaries(
    manifest: PhaseManifest,
    results,
    window_config: PhaseWindowConfig,
    *,
    tubelet_size: int,
) -> tuple[Mapping[str, Any], ...]:
    dataset = PhaseVideoDataset(
        manifest,
        [
            PhaseSelection(
                result.video_id,
                result.phase_name,
                result.span_index,
                result.retrieval_score,
            )
            for result in results
        ],
        ImageSequenceFrameDecoder(num_views=1),
        window_config,
    )
    summaries = []
    experiences = []
    for index in range(len(dataset)):
        experience = dataset[index]
        experiences.append(experience)
        sampled = tuple(experience.metadata["sampled_original_frames"])
        mask = experience.phase_frame_mask.tolist()
        summaries.append(
            {
                "video_id": experience.video_id,
                "phase_name": experience.phase_name,
                "sampled_original_frames": list(sampled),
                "phase_frame_mask": mask,
                "target_original_frames": [
                    frame for frame, weight in zip(sampled, mask) if weight > 0
                ],
                "context_original_frames": [
                    frame for frame, weight in zip(sampled, mask) if weight == 0
                ],
            }
        )
    token_batch = PhaseVideoCollator(tubelet_size)(experiences)
    for summary, token_mask in zip(summaries, token_batch.phase_token_mask.tolist()):
        summary["future_phase_token_mask"] = token_mask
    return tuple(summaries)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-fixture",
        default="tests/fixtures/m4_libero_manual_boundary_audit_v1.json",
    )
    parser.add_argument("--capture-root", default=".")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--weights-revision", default=DEFAULT_WEIGHTS_REVISION)
    parser.add_argument("--output-dir", default=".runtime/m3_libero_phase_bank_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--pre-context-frames", type=int, default=4)
    parser.add_argument("--post-context-frames", type=int, default=4)
    parser.add_argument("--phase-confidence", type=float, default=0.5)
    parser.add_argument("--quality-score", type=float, default=0.5)
    parser.add_argument("--nominal-fps", type=float, default=20.0)
    parser.add_argument(
        "--contact-query-video-id", default="real-libero_spatial-0-init-0"
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(17)

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest, audit = build_manifest_from_boundary_audit(
        args.audit_fixture,
        capture_root=args.capture_root,
        phase_confidence=args.phase_confidence,
        quality_score=args.quality_score,
        nominal_fps=args.nominal_fps,
    )
    manifest_path = output_dir / "manifest.json"
    _write_json_atomic(manifest_path, phase_manifest_to_dict(manifest))
    manifest = PhaseManifest.load(manifest_path)

    window_config = PhaseWindowConfig(
        num_frames=args.num_frames,
        pre_context_frames=args.pre_context_frames,
        post_context_frames=args.post_context_frames,
    )
    batches, encoded_windows = build_encoder_batches(manifest, window_config)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA/MetaX device is unavailable")
    weights = Path(args.weights).resolve()
    if not (weights / "model.safetensors").is_file():
        raise FileNotFoundError(weights / "model.safetensors")
    from transformers import AutoModel, AutoVideoProcessor

    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()
    model = AutoModel.from_pretrained(weights, local_files_only=True).to(device).eval()
    processor = AutoVideoProcessor.from_pretrained(weights, local_files_only=True)
    model_load_seconds = time.perf_counter() - load_started

    encoder = VJEPA2PhaseEncoder(model, processor)
    encode_started = time.perf_counter()
    entries = encode_phase_batches(batches, encoder)
    encode_seconds = time.perf_counter() - encode_started
    cache_path = output_dir / "phase_embeddings.pt"
    save_phase_embedding_cache(cache_path, entries)
    restored_entries = load_phase_embedding_cache(cache_path)
    fingerprint = phase_visual_entries_fingerprint(restored_entries)
    if fingerprint != phase_visual_entries_fingerprint(entries):
        raise RuntimeError("phase embedding cache round trip changed entry vectors")

    index = PhaseEmbeddingIndex(manifest, restored_entries)
    metrics, search_seconds = evaluate_exact_index(index)
    phase_coverage: dict[str, int] = {}
    for entry in restored_entries:
        phase_coverage[entry.phase_name] = phase_coverage.get(entry.phase_name, 0) + 1

    try:
        contact_entry = next(
            entry
            for entry in restored_entries
            if entry.video_id == args.contact_query_video_id
            and entry.phase_name == "contact"
        )
    except StopIteration as error:
        raise ValueError("contact query video has no encoded contact phase") from error
    contact_query = _entry_query(
        contact_entry,
        manifest,
        excluded_video_ids=(contact_entry.video_id,),
    )
    contact_results = index.search(
        contact_query,
        PhaseRetrievalConfig(top_k=2, diversity_fields=("scene_id",)),
    )
    if not contact_results or any(
        result.phase_name != "contact" for result in contact_results
    ):
        raise RuntimeError("contact query returned an empty or non-contact selection")
    if len({result.video_id for result in contact_results}) != len(contact_results):
        raise RuntimeError("contact query returned duplicate source videos")
    selection_path = output_dir / "contact_selections.json"
    save_phase_retrieval_results(selection_path, contact_results)
    contact_windows = _selected_window_summaries(
        manifest,
        contact_results,
        window_config,
        tubelet_size=encoder.tubelet_size,
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "scope": (
            "Real LIBERO RGB plus real frozen V-JEPA2 engineering smoke only; "
            "not a policy-success, retrieval-generalization, or paper-effect result."
        ),
        "backend": "exact PhaseEmbeddingIndex (FAISS not required)",
        "weights": {
            "path": str(weights),
            "revision": args.weights_revision,
        },
        "device": {
            "requested": str(device),
            "name": (
                torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
            ),
            "peak_allocated_bytes": (
                torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
            ),
        },
        "inputs": {
            "boundary_fixture": str(Path(args.audit_fixture).resolve()),
            "boundary_fixture_sha256": _sha256(Path(args.audit_fixture)),
            "capture_root": str(Path(args.capture_root).resolve()),
            "independent_human_verified": audit.provenance.get(
                "independent_human_verified"
            ),
            "paper_use_status": audit.provenance.get("paper_use_status"),
        },
        "bank": {
            "video_count": len(manifest),
            "entry_count": len(restored_entries),
            "embedding_dimension": index.visual_dimension,
            "phase_coverage": dict(sorted(phase_coverage.items())),
            "window_frames": args.num_frames,
            "encoded_windows": list(encoded_windows),
            "embedding_fingerprint": fingerprint,
            "cache_round_trip_verified": True,
        },
        "timing": {
            "model_load_seconds": model_load_seconds,
            "encode_seconds": encode_seconds,
            "encode_ms_per_entry": 1000 * encode_seconds / len(restored_entries),
            "exact_search_seconds": search_seconds,
            "exact_search_ms_per_query": (
                1000
                * search_seconds
                / metrics["timed_search_query_count"]
            ),
        },
        "retrieval": metrics,
        "contact_only_selection": {
            "query_video_id": contact_entry.video_id,
            "query_phase": contact_entry.phase_name,
            "query_video_excluded": True,
            "selected": [result.as_selection_dict() for result in contact_results],
            "selected_windows": list(contact_windows),
            "all_selected_phases_match_query": all(
                result.phase_name == contact_entry.phase_name
                for result in contact_results
            ),
            "all_selected_token_masks_nonempty": all(
                any(weight > 0 for weight in window["future_phase_token_mask"])
                for window in contact_windows
            ),
            "unique_video_count": len({result.video_id for result in contact_results}),
            "selection_path": str(selection_path),
        },
        "outputs": {
            "manifest": str(manifest_path),
            "embedding_cache": str(cache_path),
        },
        "limitations": [
            "Only three short deterministic-controller LIBERO captures are present.",
            "The phase labels were reviewed with prior oracle knowledge and are not independently human verified.",
            "Self-query Recall@1 checks cache/index identity, not unseen-query retrieval.",
            "Leave-one-video-out relevance is defined only by phase coverage, not independent semantic relevance judgments.",
            "No TTT update or learned-policy rollout is evaluated by this command.",
        ],
    }
    report_path = output_dir / "report.json"
    _write_json_atomic(report_path, report)
    print(
        json.dumps(
            {
                "report": str(report_path),
                "videos": len(manifest),
                "entries": len(restored_entries),
                "embedding_dimension": index.visual_dimension,
                "phase_coverage": phase_coverage,
                "self_recall_at_1": metrics["self_query_at_1"]["recall_at_k"],
                "self_correct_phase_recall_at_1": metrics["self_query_at_1"][
                    "correct_phase_recall_at_k"
                ],
                "contact_videos": [
                    result.video_id for result in contact_results
                ],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
