"""Resolve phase-bank inputs before loading a policy or starting a rollout.

The contact-bank defaults implement its documented, frozen 8-frame protocol.
Other banks retain the legacy 8/4/4 window. Explicit YAML/CLI conflicts fail
rather than silently changing a registered experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

from metattt.data import PhaseSelection, PhaseVideoCollator, PhaseWindowConfig, load_phase_selections
from metattt.data.phase_window import plan_phase_window
from metattt.memory import PhaseManifest


def _path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve(strict=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class PhaseBankRuntime:
    manifest_path: Path
    manifest: PhaseManifest
    video_root: Path
    decode_size: tuple[int, int] | None
    window: PhaseWindowConfig
    tubelet_size: int
    config_path: Path | None

    def build_collator(self, actual_tubelet_size: int) -> PhaseVideoCollator:
        if actual_tubelet_size != self.tubelet_size:
            raise ValueError("phase-bank tubelet_size differs from the checkpoint")
        return PhaseVideoCollator(tubelet_size=actual_tubelet_size)

    def as_report_dict(self) -> dict[str, Any]:
        modes = {v.metadata.get("decoder") for v in self.manifest}
        if modes == {"multi_view_opencv"}:
            protocol = "declared_dual_view_primary_and_wrist_mp4"
        elif modes == {"multi_view_image_sequence"}:
            protocol = "declared_dual_view_agentview_and_wrist"
        else:
            protocol = "repeat_single_reviewed_agentview_into_two_model_views"
        return {
            "manifest_path": str(self.manifest_path),
            "video_root": str(self.video_root),
            "phase_video_config": str(self.config_path) if self.config_path else None,
            "phase_video_config_sha256": _sha256(self.config_path) if self.config_path else None,
            "decode_size": list(self.decode_size) if self.decode_size else None,
            "pre_context_frames": self.window.pre_context_frames,
            "post_context_frames": self.window.post_context_frames,
            "num_frames": self.window.num_frames,
            "tubelet_size": self.tubelet_size,
            "adaptation_view_protocol": protocol,
        }


def resolve_phase_bank_runtime(
    *,
    project_root: Path,
    bank_dir: Path | None,
    manifest_path: Path | None = None,
    phase_video_config: Path | None = None,
    num_frames: int | None = None,
    pre_context_frames: int | None = None,
    post_context_frames: int | None = None,
    camera_size: int = 256,
) -> PhaseBankRuntime:
    """Resolve repository-relative CLI/YAML paths independently of shell cwd."""

    root = project_root.resolve()
    if bank_dir is None:
        bank = root / ".runtime/m3_libero_phase_bank_v1"
    else:
        bank = (bank_dir if bank_dir.is_absolute() else root / bank_dir).resolve()
    config_path = _path(phase_video_config, root) if phase_video_config else None
    settings: dict[str, Any] = {}
    if config_path:
        import yaml

        settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))["datasets"]["video_data"]
        # The runner currently implements this exact loss/masking contract. Do
        # not accept a config whose semantics it would silently ignore.
        supported = {
            "mask_mode": "hard", "soft_boundary_frames": 0,
            "short_video_policy": "error", "tubelet_reduction": "mean",
            "strict_tubelets": True, "retrieval_weight_mode": "uniform",
            "empty_target": "error",
        }
        for key, value in supported.items():
            if settings.get(key, value) != value:
                raise ValueError(f"unsupported runner phase-video setting: {key}")
    configured_manifest = (
        _path(settings["phase_manifest"], root) if "phase_manifest" in settings else None
    )
    explicit_manifest = _path(manifest_path, root) if manifest_path else None
    if explicit_manifest and configured_manifest and explicit_manifest != configured_manifest:
        raise ValueError("--phase-manifest conflicts with the phase-video config")
    selected = explicit_manifest or configured_manifest
    if selected is None:
        candidates = [
            bank / name for name in ("manifest.json", "rh20t_contact_phase_manifest.json")
            if (bank / name).is_file()
        ]
        if len(candidates) != 1:
            raise ValueError("phase bank requires one manifest; pass --phase-manifest explicitly")
        selected = candidates[0]
    if not selected.is_file():
        raise ValueError("phase manifest must be a file")
    if bank_dir is not None and selected.parent != bank:
        raise ValueError("phase manifest/config conflicts with --phase-bank-dir")
    manifest = PhaseManifest.load(selected)
    if "decoder" in settings and {v.metadata.get("decoder") for v in manifest} != {settings["decoder"]}:
        raise ValueError("phase-video decoder conflicts with the manifest")
    for video in manifest:
        declared = video.metadata.get("required_views")
        if declared is not None and "view_names" in settings and list(declared) != list(settings["view_names"]):
            raise ValueError("phase-video view_names conflicts with the manifest")
        if declared is not None and settings.get("num_views", len(declared)) != len(declared):
            raise ValueError("phase-video num_views conflicts with the manifest")
        if settings.get("canonical_view", "primary") != video.metadata.get("canonical_view", "primary"):
            raise ValueError("phase-video canonical_view conflicts with the manifest")
    is_contact_bank = all(
        v.source == "RoboInter-Data/RH20T"
        and v.metadata.get("decoder") == "multi_view_opencv"
        and isinstance(v.metadata.get("contact_frame"), int)
        for v in manifest
    )
    defaults = (8, 3, 2) if is_contact_bank else (8, 4, 4)
    values = []
    for name, explicit, default in zip(
        ("num_frames", "pre_context_frames", "post_context_frames"),
        (num_frames, pre_context_frames, post_context_frames), defaults,
    ):
        configured = settings.get(name)
        if explicit is not None and configured is not None and explicit != configured:
            raise ValueError(f"CLI {name} conflicts with the phase-video config")
        value = explicit if explicit is not None else settings.get(name, default)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
        values.append(value)
    window = PhaseWindowConfig(
        num_frames=values[0], pre_context_frames=values[1], post_context_frames=values[2]
    )
    tubelet = settings.get("tubelet_size", 2)
    if not isinstance(tubelet, int) or isinstance(tubelet, bool) or tubelet <= 0:
        raise ValueError("tubelet_size must be a positive integer")
    if window.num_frames % tubelet:
        raise ValueError("num_frames must be divisible by tubelet_size")
    if is_contact_bank:
        if tuple(values) != (8, 3, 2) or tubelet != 2:
            raise ValueError("RoboInter contact protocol requires num_frames=8, pre=3, post=2, tubelet=2")
        for video in manifest:
            plan = plan_phase_window(video, "contact", window)
            if video.metadata["contact_frame"] not in plan.original_frame_indices:
                raise ValueError(f"{video.video_id}: contact frame is not sampled")
    size = settings.get("decode_size", (camera_size, camera_size))
    if isinstance(size, int) and not isinstance(size, bool):
        size = (size, size)
    if size is not None:
        if not isinstance(size, (list, tuple)) or len(size) != 2 or any(
            not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in size
        ):
            raise ValueError("decode_size must be null or a positive [height, width] pair")
        size = tuple(size)
    video_root = _path(settings["video_root"], root) if "video_root" in settings else selected.parent
    if not video_root.is_dir():
        raise ValueError("video_root must be a directory")
    from metattt.data import build_phase_bank_decoder

    build_phase_bank_decoder(manifest, output_size=size, video_root=video_root)
    return PhaseBankRuntime(selected, manifest, video_root, size, window, tubelet, config_path)


def load_fixed_source_split(
    manifest: PhaseManifest,
    train_file: Path,
    validation_file: Path,
    *,
    train_count: int = 4,
    validation_count: int | None = None,
) -> tuple[tuple[PhaseSelection, ...], tuple[PhaseSelection, ...]]:
    """Explicit fixed-order smoke, NOT failure-conditioned Top-K retrieval.

    Validate the entire candidate files before truncating, so a held-out leak
    cannot disappear just because it falls after the selected prefix.
    """

    train = load_phase_selections(train_file)
    validation = load_phase_selections(validation_file)
    ids = [s.video_id for s in train + validation]
    if len(ids) != len(set(ids)):
        raise ValueError("fixed source files require unique, disjoint train/held-out videos")
    for split, selections in (("train", train), ("heldout", validation)):
        for selection in selections:
            video = manifest[selection.video_id]
            if selection.span_index >= len(video.spans_for(selection.phase_name)):
                raise ValueError(f"missing selected phase for {selection.video_id}")
            declared = video.metadata.get("split")
            if declared in {"train", "heldout"} and declared != split:
                raise ValueError(f"{selection.video_id}: source file contradicts manifest split")
    if validation_count is None:
        validation_count = len(validation)
    for name, count, pool in (("train", train_count, train), ("validation", validation_count, validation)):
        if not isinstance(count, int) or isinstance(count, bool) or not 0 < count <= len(pool):
            raise ValueError(f"{name} count must be positive and not exceed the selection file")
    return train[:train_count], validation[:validation_count]
