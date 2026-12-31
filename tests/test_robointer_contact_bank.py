"""Coverage for the RoboInter-RH20T multi-view contact experience bank.

The suite has three layers:

1. unit tests for :class:`MultiViewOpenCVFrameDecoder` against synthetic MP4/AVI
   clips written by OpenCV;
2. a regeneration test for :mod:`metattt.scripts.build_robointer_contact_manifest`
   on a miniature synthetic bank;
3. loader-level tests showing that the committed
   ``configs/robointer_contact_v1.yaml`` settings drive a real
   ``PhaseTokenBatch``, including the standalone-config regression where no
   upstream ``framework`` block exists.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from metattt.data import (
    MultiViewOpenCVFrameDecoder,
    PhaseVideoCollator,
    PhaseVideoDataset,
    build_phase_bank_decoder,
    build_phase_video_dataloader,
    load_phase_selections,
)
from metattt.data.phase_window import PhaseWindowConfig
from metattt.memory import PhaseManifest
from metattt.scripts.build_robointer_contact_manifest import build as build_bank_artifacts

cv2 = pytest.importorskip("cv2")

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMITTED_BANK = REPO_ROOT / "robointer_contact_bank"
COMMITTED_CONFIG = REPO_ROOT / "configs" / "robointer_contact_v1.yaml"
VIEW_NAMES = ("primary", "wrist")


def _write_view_clip(
    path: Path,
    levels: list[int],
    size: tuple[int, int] = (6, 8),
    *,
    codec: str = "MJPG",
) -> None:
    """Write a grayscale ramp clip so decoded order is verifiable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = size
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*codec), 10.0, (width, height)
    )
    if not writer.isOpened():  # pragma: no cover - codec dependent
        pytest.skip(f"OpenCV {codec} writer is unavailable")
    try:
        for level in levels:
            writer.write(np.full((height, width, 3), level, dtype=np.uint8))
    finally:
        writer.release()


def _write_two_view_clip(
    root: Path,
    *,
    name: str = "clip.avi",
    num_frames: int = 12,
    wrist_offset: int = 100,
) -> Path:
    levels = [index * 10 for index in range(num_frames)]
    for view in VIEW_NAMES:
        offset = wrist_offset if view == "wrist" else 0
        _write_view_clip(root / view / name, [min(255, level + offset) for level in levels])
    return root / "primary" / name


def _namespace(value):
    if isinstance(value, dict):
        return type("Node", (), {key: _namespace(item) for key, item in value.items()})()
    return value


def _video_config(
    root: Path, *, num_frames: int = 8, include_num_frames: bool = True
) -> dict:
    config = {
        "phase_manifest": str(root / "phase_manifest.json"),
        "video_root": str(root),
        "decoder": "multi_view_opencv",
        "view_names": list(VIEW_NAMES),
        "canonical_view": "primary",
        "decode_size": [4, 5],
        "tubelet_size": 2,
        "pre_context_frames": 3,
        "post_context_frames": 2,
        "mask_mode": "hard",
        "short_video_policy": "error",
        "tubelet_reduction": "mean",
        "strict_tubelets": True,
        "retrieval_weight_mode": "uniform",
        "empty_target": "error",
        "per_device_batch_size": 2,
        "num_workers": 0,
        "shuffle": False,
        "pin_memory": False,
        "selections": [{"video_id": "clip-0", "phase_name": "contact", "span_index": 0}],
    }
    if include_num_frames:
        config["num_frames"] = num_frames
    return config


def _write_synthetic_bank(root: Path, *, num_frames: int = 12) -> Path:
    """Create a two-episode synthetic bank laid out like the RoboInter bank."""

    episodes = (
        ("related", "train", 1, 5),
        ("harmful", "train", 2, 7),
    )
    items: dict[str, list[dict]] = {
        "related_train": [],
        "related_heldout": [],
        "harmful": [],
        "irrelevant": [],
    }
    for category, split, episode_index, contact in episodes:
        for view in VIEW_NAMES:
            _write_view_clip(
                root / category / split / view / f"episode_{episode_index:06d}.mp4",
                [index * 10 for index in range(num_frames)],
                codec="mp4v",
            )
        row = {
            "episode_index": episode_index,
            "task": f"task-{episode_index}",
            "length": num_frames,
            "contact_frame": contact,
            "contact_quality": "Primary",
            "primitive_skill": "pick",
            "category": category,
            "split": split,
            "fps": 10,
            "phase_span": [contact - 1, contact + 2],
            "context_window": [contact - 4, contact + 4],
            "num_context_frames": 8,
            "camera_views": list(VIEW_NAMES),
            "action_used_for_TTT": False,
        }
        if category == "related":
            key = "related_train" if split == "train" else "related_heldout"
        else:
            key = category
        items[key].append(row)
    bank_manifest = {
        "schema_version": 2,
        "bank_id": "synthetic-test-bank",
        "dataset": "InternRobotics/RoboInter-Data",
        "subset": "RH20T",
        "counts": {
            "related_total": 1,
            "related_train": 1,
            "related_heldout": 0,
            "harmful": 1,
            "irrelevant": 0,
        },
        "ttt_recommendation": {
            "source_top_k": 1,
            "update_steps": 3,
            "learning_rate": 1e-5,
            "train_only_from": ["related_train"],
            "validation": "related_heldout",
            "rollback_required": True,
        },
        "phase_protocol": {
            "phase_span_relative_to_contact": [-1, 2],
            "context_window_relative_to_contact": [-4, 4],
        },
        "items": items,
    }
    (root / "contact_bank_manifest_v2.json").write_text(
        json.dumps(bank_manifest, indent=2), encoding="utf-8"
    )
    return root


def _synthetic_manifest(root: Path, *, num_frames: int = 12) -> Path:
    manifest = {
        "videos": [
            {
                "video_id": "clip-0",
                "video_path": "primary/clip.avi",
                "num_frames": num_frames,
                "fps": 10.0,
                "instruction": "pick up the block",
                "phase_spans": [
                    {
                        "phase_name": "contact",
                        "start_frame": 4,
                        "end_frame": 7,
                        "confidence": 1.0,
                        "metadata": {"contact_frame": 5},
                    }
                ],
                "metadata": {
                    "decoder": "multi_view_opencv",
                    "required_views": list(VIEW_NAMES),
                    "canonical_view": "primary",
                },
            }
        ]
    }
    path = root / "phase_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def test_decoder_reads_both_views_at_requested_indices(tmp_path: Path) -> None:
    video_path = _write_two_view_clip(tmp_path)
    decoder = MultiViewOpenCVFrameDecoder(
        VIEW_NAMES, canonical_view="primary", output_size=(4, 5), video_root=tmp_path
    )

    video = decoder("primary/clip.avi", (0, 4, 11))

    assert video.shape == (2, 3, 3, 4, 5)
    assert video.dtype == torch.uint8
    # Frames are decoded in the requested order, not sequentially.
    assert video[0, 0].float().mean() < video[0, 1].float().mean()
    assert video[0, 1].float().mean() < video[0, 2].float().mean()
    # Both views are real and differ from each other.
    assert not torch.equal(video[0], video[1])


def test_decoder_rejects_path_outside_canonical_view(tmp_path: Path) -> None:
    _write_two_view_clip(tmp_path)
    decoder = MultiViewOpenCVFrameDecoder(VIEW_NAMES, video_root=tmp_path)

    with pytest.raises(ValueError, match="must be inside"):
        decoder("wrist/clip.avi", (0,))


@pytest.mark.parametrize(
    "kwargs, message",
    (
        ({"view_names": ()}, "must not be empty"),
        ({"view_names": ("primary", "primary")}, "must be unique"),
        ({"view_names": ("primary", "wrist"), "canonical_view": "side"}, "canonical_view"),
        ({"view_names": ("primary", "..")}, "safe directory names"),
        ({"view_names": ("primary", ".")}, "safe directory names"),
        ({"view_names": ("primary", "a/b")}, "safe directory names"),
        ({"view_names": ("primary", "a\\b")}, "safe directory names"),
        ({"output_size": (4, 0)}, "positive"),
        ({"output_size": (4, 5, 6)}, "positive"),
    ),
)
def test_decoder_validates_configuration(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        MultiViewOpenCVFrameDecoder(**kwargs)


def test_decoder_rejects_bad_frame_indices(tmp_path: Path) -> None:
    video_path = _write_two_view_clip(tmp_path)
    decoder = MultiViewOpenCVFrameDecoder(VIEW_NAMES, video_root=tmp_path)

    with pytest.raises(ValueError, match="must not be empty"):
        decoder("primary/clip.avi", ())
    with pytest.raises(ValueError, match="non-negative integers"):
        decoder("primary/clip.avi", (-1,))
    with pytest.raises(ValueError, match="non-negative integers"):
        decoder("primary/clip.avi", (0.5,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="outside video"):
        decoder("primary/clip.avi", (0, 12))


def test_decoder_rejects_views_with_different_lengths(tmp_path: Path) -> None:
    _write_view_clip(tmp_path / "primary" / "clip.avi", [10, 20, 30, 40])
    _write_view_clip(tmp_path / "wrist" / "clip.avi", [10, 20, 30])
    decoder = MultiViewOpenCVFrameDecoder(VIEW_NAMES, video_root=tmp_path)

    with pytest.raises(ValueError, match="identical frame counts"):
        decoder("primary/clip.avi", (0, 2))


def test_decoder_reports_missing_view(tmp_path: Path) -> None:
    _write_view_clip(tmp_path / "primary" / "clip.avi", [10, 20, 30, 40])
    decoder = MultiViewOpenCVFrameDecoder(VIEW_NAMES, video_root=tmp_path)

    with pytest.raises(RuntimeError, match="unable to open video"):
        decoder("primary/clip.avi", (0,))


def test_build_robointer_contact_manifest_is_reproducible(tmp_path: Path) -> None:
    bank = _write_synthetic_bank(tmp_path / "bank")
    outputs = build_bank_artifacts(bank)

    assert [path.name for path in outputs] == [
        "rh20t_contact_phase_manifest.json",
        "related_train_selections.json",
        "related_heldout_selections.json",
        "all_150_contact_selections.json",
    ]
    manifest = json.loads((bank / "rh20t_contact_phase_manifest.json").read_text("utf-8"))
    assert [video["video_id"] for video in manifest["videos"]] == [
        "rh20t_000001",
        "rh20t_000002",
    ]
    related = manifest["videos"][0]
    assert related["video_path"] == "related/train/primary/episode_000001.mp4"
    assert related["phase_spans"][0]["start_frame"] == 4
    assert related["phase_spans"][0]["end_frame"] == 7
    assert related["metadata"]["required_views"] == ["primary", "wrist"]
    harmful = manifest["videos"][1]
    assert harmful["metadata"]["category"] == "harmful"
    assert harmful["video_path"] == "harmful/train/primary/episode_000002.mp4"

    all_selections = json.loads((bank / "all_150_contact_selections.json").read_text("utf-8"))
    assert [row["video_id"] for row in all_selections["selections"]] == [
        "rh20t_000001",
        "rh20t_000002",
    ]
    assert json.loads((bank / "related_train_selections.json").read_text("utf-8")) == {
        "selections": all_selections["selections"][:1]
    }

    first = {path.name: path.read_bytes() for path in outputs}
    build_bank_artifacts(bank)
    for name, payload in first.items():
        assert (bank / name).read_bytes() == payload


def test_loader_builds_phase_batch_without_framework_block(tmp_path: Path) -> None:
    """A standalone MetaTTT phase config must not dereference ``framework``."""

    video_path = _write_two_view_clip(tmp_path, num_frames=12)
    assert video_path.is_file()
    _synthetic_manifest(tmp_path, num_frames=12)
    config = _namespace({"datasets": {"video_data": _video_config(tmp_path)}})

    loader = build_phase_video_dataloader(config)
    batch = next(iter(loader))

    assert batch.video.shape == (1, 2, 8, 3, 4, 5)
    assert batch.video_id == ("clip-0",)
    assert float(batch.phase_token_mask.sum()) > 0
    assert batch.phase_token_mask.shape == (1, 3)


def test_loader_falls_back_to_framework_num_frames(tmp_path: Path) -> None:
    _write_two_view_clip(tmp_path, num_frames=12)
    _synthetic_manifest(tmp_path, num_frames=12)
    config = _namespace(
        {
            "datasets": {"video_data": _video_config(tmp_path, include_num_frames=False)},
            "framework": {"vj2_model": {"num_frames": 8}},
        }
    )

    batch = next(iter(build_phase_video_dataloader(config)))

    assert batch.video.shape == (1, 2, 8, 3, 4, 5)


def test_loader_resolves_retrieval_selection_file(tmp_path: Path) -> None:
    _write_two_view_clip(tmp_path, num_frames=12)
    _synthetic_manifest(tmp_path, num_frames=12)
    selection_path = tmp_path / "selections.json"
    selection_path.write_text(
        json.dumps(
            {"selections": [{"video_id": "clip-0", "phase_name": "contact", "span_index": 0}]}
        ),
        encoding="utf-8",
    )
    video_config = _video_config(tmp_path)
    del video_config["selections"]
    video_config["selection_file"] = str(selection_path)
    config = _namespace({"datasets": {"video_data": video_config}})

    batch = next(iter(build_phase_video_dataloader(config)))

    assert batch.video_id == ("clip-0",)
    assert load_phase_selections(selection_path)[0].video_id == "clip-0"


def test_phase_bank_decoder_selects_multi_view_opencv(tmp_path: Path) -> None:
    _write_two_view_clip(tmp_path, num_frames=12)
    _synthetic_manifest(tmp_path, num_frames=12)
    manifest = PhaseManifest.load(tmp_path / "phase_manifest.json")

    decoder = build_phase_bank_decoder(
        manifest, output_size=(4, 5), video_root=tmp_path
    )
    decoded = decoder("primary/clip.avi", (0, 11))

    assert isinstance(decoder, MultiViewOpenCVFrameDecoder)
    assert decoder.view_names == VIEW_NAMES
    assert decoded.shape == (2, 2, 3, 4, 5)


def test_phase_bank_decoder_rejects_mixed_modes(tmp_path: Path) -> None:
    payload = {
        "videos": [
            {
                "video_id": "a",
                "video_path": "primary/a.avi",
                "num_frames": 4,
                "fps": 10.0,
                "instruction": "task",
                "phase_spans": [
                    {"phase_name": "contact", "start_frame": 1, "end_frame": 3}
                ],
                "metadata": {
                    "decoder": "multi_view_opencv",
                    "required_views": ["primary", "wrist"],
                },
            },
            {
                "video_id": "b",
                "video_path": "primary/b.avi",
                "num_frames": 4,
                "fps": 10.0,
                "instruction": "task",
                "phase_spans": [
                    {"phase_name": "contact", "start_frame": 1, "end_frame": 3}
                ],
                "metadata": {"decoder": "opencv"},
            },
        ]
    }
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = PhaseManifest.load(path)

    with pytest.raises(ValueError, match="mixes unsupported"):
        build_phase_bank_decoder(manifest)


@pytest.mark.skipif(
    not (COMMITTED_BANK / "rh20t_contact_phase_manifest.json").is_file(),
    reason="committed RoboInter contact bank is unavailable",
)
def test_committed_config_realizes_documented_contact_window() -> None:
    """The shipped config must sample the annotated contact frame itself."""

    import yaml

    settings = yaml.safe_load(COMMITTED_CONFIG.read_text("utf-8"))["datasets"]["video_data"]
    configured = Path(settings["phase_manifest"])
    manifest_path = (
        configured
        if configured.is_file()
        else COMMITTED_BANK / "rh20t_contact_phase_manifest.json"
    )
    manifest = PhaseManifest.load(manifest_path)
    decoder = build_phase_bank_decoder(
        manifest,
        output_size=tuple(int(size) for size in settings["decode_size"]),
        video_root=COMMITTED_BANK,
    )
    selections = load_phase_selections(
        COMMITTED_BANK / "related_train_selections.json"
    )[:3]
    dataset = PhaseVideoDataset(
        manifest,
        selections,
        decoder,
        PhaseWindowConfig(
            num_frames=int(settings["num_frames"]),
            pre_context_frames=int(settings["pre_context_frames"]),
            post_context_frames=int(settings["post_context_frames"]),
            mask_mode=settings["mask_mode"],
            soft_boundary_frames=int(settings["soft_boundary_frames"]),
            short_video_policy=settings["short_video_policy"],
        ),
    )
    assert len(dataset) == 3
    for index in range(len(dataset)):
        experience = dataset[index]
        contact_frame = experience.metadata["contact_frame"]
        assert contact_frame in experience.metadata["sampled_original_frames"], (
            f"{experience.video_id}: annotated contact frame {contact_frame} "
            f"is not in {experience.metadata['sampled_original_frames']}"
        )
        assert float(experience.phase_frame_mask.sum()) == 3.0

    collator = PhaseVideoCollator(
        tubelet_size=int(settings["tubelet_size"]),
        reduction=settings["tubelet_reduction"],
        strict_tubelets=bool(settings["strict_tubelets"]),
        drop_first_encoded_step=True,
        retrieval_weight_mode=settings["retrieval_weight_mode"],
        empty_target=settings["empty_target"],
    )
    batch = collator([dataset[index] for index in range(len(dataset))])

    assert batch.video.shape == (3, 2, 8, 3, 256, 256)
    assert batch.phase_token_mask.shape == (3, 3)
    assert torch.allclose(
        batch.phase_token_mask.sum(dim=1), torch.full((3,), 1.5)
    ), batch.phase_token_mask
    assert batch.lang == tuple(item.instruction for item in (dataset[0], dataset[1], dataset[2]))


@pytest.mark.skipif(
    not (COMMITTED_BANK / "rh20t_contact_phase_manifest.json").is_file(),
    reason="committed RoboInter contact bank is unavailable",
)
def test_committed_config_drives_the_dataloader_directly() -> None:
    """The shipped config must be usable on its own, without the upstream block."""

    import yaml

    settings = dict(
        yaml.safe_load(COMMITTED_CONFIG.read_text("utf-8"))["datasets"]["video_data"]
    )
    settings.pop("dataset_py", None)
    for key in ("phase_manifest", "selection_file", "video_root"):
        candidate = Path(settings[key])
        settings[key] = str(candidate if candidate.is_absolute() else REPO_ROOT / candidate)
    config = _namespace({"datasets": {"video_data": settings}})

    loader = build_phase_video_dataloader(config)
    batch = next(iter(loader))

    assert batch.video.shape == (4, 2, 8, 3, 256, 256)
    assert batch.video_id == (
        "rh20t_077000",
        "rh20t_077001",
        "rh20t_077002",
        "rh20t_077003",
    )
    assert torch.allclose(
        batch.phase_token_mask.sum(dim=1), torch.full((4,), 1.5)
    ), batch.phase_token_mask
    assert list(batch.retrieval_weight) == [1.0, 1.0, 1.0, 1.0]


def test_bank_json_uses_frozen_crlf_on_every_platform(tmp_path: Path) -> None:
    bank = _write_synthetic_bank(tmp_path / "bank")
    build_bank_artifacts(bank)
    for path in bank.glob("*.json"):
        if path.name == "contact_bank_manifest_v2.json":
            continue
        payload = path.read_bytes()
        assert b"\r\n" in payload
        assert b"\n" not in payload.replace(b"\r\n", b"")
