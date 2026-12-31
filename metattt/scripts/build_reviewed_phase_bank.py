"""Encode a validated, independently reviewed multi-view phase manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from metattt.data import MultiViewImageSequenceFrameDecoder, PhaseWindowConfig
from metattt.memory import (
    PhaseEmbeddingIndex,
    PhaseManifest,
    PhaseRetrievalConfig,
    PhaseRetrievalQuery,
    VJEPA2PhaseEncoder,
    encode_phase_batches,
    load_phase_embedding_cache,
    phase_visual_entries_fingerprint,
    save_phase_embedding_cache,
    save_phase_retrieval_results,
)
from metattt.scripts.build_libero_phase_bank import (
    build_encoder_batches,
    evaluate_exact_index,
)


SCHEMA_VERSION = "metattt.reviewed_phase_bank.v1"
DEFAULT_WEIGHTS_REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"


@dataclass(frozen=True, slots=True)
class ReviewedManifestProfile:
    bundle_id: str
    annotations_sha256: str
    required_views: tuple[str, ...]
    frame_pattern: str
    video_count: int
    phase_span_count: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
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
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def validate_reviewed_manifest(manifest: PhaseManifest) -> ReviewedManifestProfile:
    """Require one consistently bound, independent, not-yet-encoded review import."""

    bundle_ids: set[str] = set()
    annotation_hashes: set[str] = set()
    view_orders: set[tuple[str, ...]] = set()
    frame_patterns: set[str] = set()
    phase_span_count = 0
    for video in manifest:
        metadata = video.metadata
        bundle_id = metadata.get("bundle_id")
        annotations_sha256 = metadata.get("annotations_sha256")
        required_views = metadata.get("required_views")
        frame_pattern = metadata.get("frame_pattern")
        if not isinstance(bundle_id, str) or not bundle_id:
            raise ValueError("every reviewed video must have a bundle_id")
        if (
            not isinstance(annotations_sha256, str)
            or len(annotations_sha256) != 64
        ):
            raise ValueError("every reviewed video must bind an annotation SHA-256")
        if (
            not isinstance(required_views, list)
            or len(required_views) < 2
            or any(not isinstance(view, str) or not view for view in required_views)
        ):
            raise ValueError("reviewed videos must declare at least two required views")
        if not isinstance(frame_pattern, str) or not frame_pattern:
            raise ValueError("reviewed videos must declare a frame pattern")
        if metadata.get("independent_human_verified") is not True:
            raise ValueError("reviewed videos must be independently human verified")
        if metadata.get("paper_use_status") != "review_complete":
            raise ValueError("reviewed videos must have review_complete status")
        if metadata.get("decoder") != "multi_view_image_sequence":
            raise ValueError("reviewed videos must use the multi-view image decoder")
        if metadata.get("encoded") is not False:
            raise ValueError("input must be the immutable encoded=false import candidate")
        bundle_ids.add(bundle_id)
        annotation_hashes.add(annotations_sha256)
        view_orders.add(tuple(required_views))
        frame_patterns.add(frame_pattern)
        for span in video.phase_spans:
            if span.metadata.get("independent_human_verified") is not True:
                raise ValueError("every phase span must be independently human verified")
            if span.metadata.get("paper_use_status") != "review_complete":
                raise ValueError("every phase span must have review_complete status")
            phase_span_count += 1

    if not phase_span_count:
        raise ValueError("reviewed manifest has no phase spans")
    if any(len(values) != 1 for values in (bundle_ids, annotation_hashes, view_orders, frame_patterns)):
        raise ValueError("reviewed manifest provenance or decoder configuration is mixed")
    return ReviewedManifestProfile(
        bundle_id=next(iter(bundle_ids)),
        annotations_sha256=next(iter(annotation_hashes)),
        required_views=next(iter(view_orders)),
        frame_pattern=next(iter(frame_patterns)),
        video_count=len(manifest),
        phase_span_count=phase_span_count,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--weights-revision", default=DEFAULT_WEIGHTS_REVISION)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--pre-context-frames", type=int, default=4)
    parser.add_argument("--post-context-frames", type=int, default=4)
    parser.add_argument("--contact-top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(17)

    manifest_path = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    cache_path = output_dir / "phase_embeddings.pt"
    selection_path = output_dir / "contact_selections.json"
    report_path = output_dir / "reviewed_bank_report.json"
    for path in (cache_path, selection_path, report_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite reviewed-bank artifact: {path}")

    manifest = PhaseManifest.load(manifest_path)
    profile = validate_reviewed_manifest(manifest)
    decoder = MultiViewImageSequenceFrameDecoder(
        profile.required_views,
        frame_pattern=profile.frame_pattern,
    )
    window_config = PhaseWindowConfig(
        num_frames=args.num_frames,
        pre_context_frames=args.pre_context_frames,
        post_context_frames=args.post_context_frames,
    )
    decode_started = time.perf_counter()
    batches, encoded_windows = build_encoder_batches(
        manifest,
        window_config,
        decoder=decoder,
    )
    decode_seconds = time.perf_counter() - decode_started
    if len(batches) != profile.phase_span_count:
        raise RuntimeError("encoder batch count does not match reviewed phase spans")
    distinct_view_batches = sum(
        not torch.equal(batch.video[:, 0], batch.video[:, 1]) for batch in batches
    )
    if distinct_view_batches != len(batches):
        raise RuntimeError("one or more reviewed encoder batches duplicate both views")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA/MetaX device is unavailable")
    weights = args.weights.resolve()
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

    contact_entries = [entry for entry in restored_entries if entry.phase_name == "contact"]
    if len(contact_entries) < 2:
        raise RuntimeError("reviewed bank needs at least two contact videos")
    query_entry = contact_entries[0]
    contact_top_k = min(args.contact_top_k, len(contact_entries) - 1)
    if contact_top_k < 1:
        raise ValueError("contact-top-k must be positive")
    query = PhaseRetrievalQuery(
        phase_name="contact",
        visual_embedding=query_entry.visual_embedding,
        excluded_video_ids=(query_entry.video_id,),
    )
    contact_results = index.search(
        query,
        PhaseRetrievalConfig(top_k=contact_top_k),
    )
    if len(contact_results) != contact_top_k:
        raise RuntimeError("contact retrieval returned fewer results than requested")
    if any(result.phase_name != "contact" for result in contact_results):
        raise RuntimeError("contact retrieval returned a non-contact phase")
    if len({result.video_id for result in contact_results}) != len(contact_results):
        raise RuntimeError("contact retrieval returned duplicate videos")
    save_phase_retrieval_results(selection_path, contact_results)

    report = {
        "schema_version": SCHEMA_VERSION,
        "scope": (
            "Independently reviewed dual-view LIBERO phase-bank encoding and exact "
            "retrieval audit; not a policy-success or MetaTTT-effect result."
        ),
        "inputs": {
            "manifest": str(manifest_path),
            "manifest_sha256": _sha256(manifest_path),
            **profile.as_dict(),
        },
        "weights": {
            "path": str(weights),
            "revision": args.weights_revision,
        },
        "device": {
            "requested": str(device),
            "name": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "peak_allocated_bytes": (
                torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
            ),
        },
        "bank": {
            "entry_count": len(restored_entries),
            "embedding_dimension": index.visual_dimension,
            "phase_coverage": dict(sorted(phase_coverage.items())),
            "window_frames": args.num_frames,
            "encoded_windows": list(encoded_windows),
            "distinct_view_batch_count": distinct_view_batches,
            "embedding_fingerprint": fingerprint,
            "cache_round_trip_verified": True,
        },
        "timing": {
            "decode_seconds": decode_seconds,
            "model_load_seconds": model_load_seconds,
            "encode_seconds": encode_seconds,
            "encode_ms_per_entry": 1000 * encode_seconds / len(restored_entries),
            "exact_search_seconds": search_seconds,
        },
        "retrieval": metrics,
        "contact_only_selection": {
            "query_video_id": query_entry.video_id,
            "query_video_excluded": True,
            "selected": [result.as_selection_dict() for result in contact_results],
            "all_selected_phases_match_query": True,
            "unique_video_count": len({result.video_id for result in contact_results}),
        },
        "outputs": {
            "embedding_cache": str(cache_path),
            "embedding_cache_sha256": _sha256(cache_path),
            "contact_selection": str(selection_path),
            "contact_selection_sha256": _sha256(selection_path),
        },
        "limitations": [
            "Self-query metrics audit cache/index identity, not unseen-query relevance.",
            "Leave-one-video-out relevance is phase coverage, not an independent ranking judgment.",
            "FAISS is not installed; the exact deterministic backend remains authoritative.",
            "No TTT update or policy-success experiment is run by this command.",
        ],
    }
    _write_json_atomic(report_path, report)
    print(
        json.dumps(
            {
                "report": str(report_path),
                "videos": profile.video_count,
                "entries": len(restored_entries),
                "embedding_dimension": index.visual_dimension,
                "phase_coverage": phase_coverage,
                "self_recall_at_1": metrics["self_query_at_1"]["recall_at_k"],
                "leave_one_video_out_recall_at_1": metrics[
                    "leave_one_video_out_at_1"
                ]["recall_at_k"],
                "contact_videos": [result.video_id for result in contact_results],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
