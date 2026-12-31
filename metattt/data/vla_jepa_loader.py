"""Configuration adapter from VLA-JEPA to MetaTTT phase-video batches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from metattt.data.multiview_opencv_decoder import MultiViewOpenCVFrameDecoder
from metattt.data.opencv_decoder import OpenCVFrameDecoder
from metattt.data.phase_video_dataset import (
    PhaseSelection,
    PhaseVideoCollator,
    PhaseVideoDataset,
)
from metattt.data.phase_window import PhaseWindowConfig
from metattt.memory import PhaseManifest

_MISSING = object()


def _get(config: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(config, Mapping) and name in config:
        return config[name]
    if hasattr(config, name):
        return getattr(config, name)
    if default is _MISSING:
        raise ValueError(f"phase video config is missing required field {name!r}")
    return default


def _selection_from_mapping(raw: Mapping[str, Any]) -> PhaseSelection:
    if not isinstance(raw, Mapping):
        raise ValueError("each phase selection must be an object")
    try:
        return PhaseSelection(
            video_id=raw["video_id"],
            phase_name=raw["phase_name"],
            span_index=raw.get("span_index", 0),
            retrieval_score=raw.get("retrieval_score", 0.0),
        )
    except KeyError as error:
        raise ValueError(f"phase selection is missing {error.args[0]!r}") from error


def load_phase_selections(path: str | Path) -> tuple[PhaseSelection, ...]:
    """Load retrieval output from JSON or JSONL without changing its ordering."""

    source = Path(path)
    if source.suffix.lower() == ".jsonl":
        records: list[Mapping[str, Any]] = []
        with source.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"invalid phase selection JSONL at line {line_number}: {error}"
                    ) from error
                if not isinstance(item, Mapping):
                    raise ValueError(f"phase selection line {line_number} must be an object")
                records.append(item)
    else:
        with source.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        records = payload.get("selections") if isinstance(payload, Mapping) else payload
        if not isinstance(records, list):
            raise ValueError("phase selection JSON must be a list or contain 'selections'")
    selections = tuple(_selection_from_mapping(record) for record in records)
    if not selections:
        raise ValueError("phase selection file must contain at least one selection")
    return selections


def _resolve_selections(video_config: Any, manifest: PhaseManifest) -> tuple[PhaseSelection, ...]:
    selection_file = _get(video_config, "selection_file", None)
    inline = _get(video_config, "selections", None)
    phase_name = _get(video_config, "phase_name", None)
    configured = sum(value is not None for value in (selection_file, inline, phase_name))
    if configured != 1:
        raise ValueError(
            "configure exactly one of selection_file, inline selections, or phase_name"
        )
    if selection_file is not None:
        return load_phase_selections(selection_file)
    if inline is not None:
        if not isinstance(inline, Sequence) or isinstance(inline, (str, bytes)):
            raise ValueError("inline selections must be a sequence of objects")
        selections = tuple(_selection_from_mapping(item) for item in inline)
        if not selections:
            raise ValueError("inline selections must not be empty")
        return selections

    # Explicit all-video phase mode is useful for the required all-data/full-bank
    # baseline. It is never selected implicitly.
    selections = tuple(
        PhaseSelection(video.video_id, phase_name, span_index)
        for video in manifest
        for span_index, _span in enumerate(video.spans_for(phase_name))
    )
    if not selections:
        raise ValueError(f"manifest contains no spans for phase {phase_name!r}")
    return selections


def build_phase_video_dataloader(config: Any) -> DataLoader:
    """Build the phase-selective video loader used by the original trainer."""

    video_config = config.datasets.video_data
    manifest_path = Path(_get(video_config, "phase_manifest"))
    manifest = PhaseManifest.load(manifest_path)
    selections = _resolve_selections(video_config, manifest)

    # Resolve the frame count lazily: a standalone MetaTTT phase-video config may
    # not carry the upstream ``framework`` block at all.
    configured_frames = _get(video_config, "num_frames", None)
    if configured_frames is None:
        configured_frames = _get(
            _get(config, "framework"), "vj2_model"
        ).num_frames
    num_frames = int(configured_frames)
    tubelet_size = int(_get(video_config, "tubelet_size"))
    decoder_mode = _get(video_config, "decoder", "opencv")
    decode_size = _get(
        video_config,
        "decode_size",
        _get(video_config, "video_resolution_size", None),
    )
    video_root = _get(video_config, "video_root", manifest_path.parent)
    if decoder_mode == "multi_view_opencv":
        decoder = MultiViewOpenCVFrameDecoder(
            view_names=tuple(_get(video_config, "view_names", ("primary", "wrist"))),
            canonical_view=_get(video_config, "canonical_view", "primary"),
            output_size=decode_size,
            video_root=video_root,
        )
    elif decoder_mode == "opencv":
        decoder = OpenCVFrameDecoder(
            output_size=decode_size,
            num_views=int(_get(video_config, "num_views", 2)),
            video_root=video_root,
        )
    else:
        raise ValueError(
            f"unsupported phase video decoder={decoder_mode!r}; "
            "use 'opencv' or 'multi_view_opencv'"
        )
    dataset = PhaseVideoDataset(
        manifest,
        selections,
        decoder,
        PhaseWindowConfig(
            num_frames=num_frames,
            pre_context_frames=int(_get(video_config, "pre_context_frames")),
            post_context_frames=int(_get(video_config, "post_context_frames")),
            mask_mode=_get(video_config, "mask_mode", "hard"),
            soft_boundary_frames=int(_get(video_config, "soft_boundary_frames", 0)),
            short_video_policy=_get(video_config, "short_video_policy", "error"),
        ),
    )
    collator = PhaseVideoCollator(
        tubelet_size=tubelet_size,
        reduction=_get(video_config, "tubelet_reduction", "mean"),
        strict_tubelets=bool(_get(video_config, "strict_tubelets", True)),
        drop_first_encoded_step=True,
        retrieval_weight_mode=_get(video_config, "retrieval_weight_mode", "uniform"),
        empty_target=_get(video_config, "empty_target", "error"),
    )

    sampler = None
    if dist.is_available() and dist.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=bool(_get(video_config, "shuffle", False)))
    return DataLoader(
        dataset,
        batch_size=int(_get(video_config, "per_device_batch_size")),
        collate_fn=collator,
        num_workers=int(_get(video_config, "num_workers", 0)),
        sampler=sampler,
        shuffle=bool(_get(video_config, "shuffle", False)) if sampler is None else False,
        pin_memory=bool(_get(video_config, "pin_memory", False)),
    )
