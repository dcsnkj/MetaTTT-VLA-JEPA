"""Fail-closed audit of the RoboInter-RH20T contact experience bank.

The auditor re-derives every loader-facing artifact from
``contact_bank_manifest_v2.json`` and checks it against what is stored on disk:

1. bank manifest schema, counts, and per-episode contact/length algebra;
2. the category/split directory layout plus primary/wrist MP4 presence;
3. byte-identical regeneration of the standard ``PhaseManifest`` and of all
   selection files through :mod:`metattt.scripts.build_robointer_contact_manifest`;
4. ``PhaseManifest``/``VideoRecord`` validation and selection-set algebra
   (train/held-out disjoint, union equals the full bank, no unknown video ids);
5. phase-window planning with the frozen MetaTTT window config, including a
   non-empty contact mask after tubelet aggregation and first-step dropping;
6. optional real decoding of the planned frames from both views, comparing the
   decoded frame count with the manifest and proving the two views differ.

Any failed check is reported and makes the command exit non-zero.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from metattt.data.phase_window import PhaseWindowConfig, plan_phase_window
from metattt.localization import frame_mask_to_token_mask
from metattt.memory import PhaseManifest
from metattt.scripts.build_robointer_contact_manifest import build as rebuild_bank

BANK_MANIFEST_NAME = "contact_bank_manifest_v2.json"
PHASE_MANIFEST_NAME = "rh20t_contact_phase_manifest.json"
SELECTION_NAMES = (
    "related_train_selections.json",
    "related_heldout_selections.json",
    "harmful_selections.json",
    "irrelevant_selections.json",
    "all_150_contact_selections.json",
)
EXPECTED_COUNTS = {
    "related_total": 50,
    "related_train": 40,
    "related_heldout": 10,
    "harmful": 50,
    "irrelevant": 50,
}
EXPECTED_FULL_BANK = 150
EXPECTED_SOURCE_TOP_K = 4
DEFAULT_NUM_FRAMES = 8
DEFAULT_TUBELET_SIZE = 2
DEFAULT_PRE_CONTEXT_FRAMES = 3
DEFAULT_POST_CONTEXT_FRAMES = 2


class AuditError(RuntimeError):
    """Raised when the bank fails a hard consistency check."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _require(condition: bool, message: str, violations: list[str]) -> bool:
    if not condition:
        violations.append(message)
    return condition


def _expected_relative_path(category: str, split: str, episode_index: int, view: str) -> str:
    return f"{category}/{split}/{view}/episode_{episode_index:06d}.mp4"


def _check_bank_manifest(
    bank_dir: Path, violations: list[str]
) -> dict[str, dict[str, Any]]:
    path = bank_dir / BANK_MANIFEST_NAME
    if not path.is_file():
        raise AuditError(f"missing bank manifest: {path}")
    manifest = _load_json(path)
    _require(
        manifest.get("schema_version") == 2,
        f"{BANK_MANIFEST_NAME}: expected schema_version 2, got {manifest.get('schema_version')!r}",
        violations,
    )
    counts = manifest.get("counts", {})
    for key, expected in EXPECTED_COUNTS.items():
        _require(
            counts.get(key) == expected,
            f"{BANK_MANIFEST_NAME}: counts[{key!r}]={counts.get(key)!r}, expected {expected}",
            violations,
        )
    items = manifest.get("items")
    if not isinstance(items, Mapping):
        raise AuditError(f"{BANK_MANIFEST_NAME}: 'items' must be an object")
    observed_total = sum(len(rows) for rows in items.values())
    _require(
        observed_total == EXPECTED_FULL_BANK,
        f"{BANK_MANIFEST_NAME}: {observed_total} episodes, expected {EXPECTED_FULL_BANK}",
        violations,
    )
    protocol = manifest.get("phase_protocol", {})
    _require(
        tuple(protocol.get("phase_span_relative_to_contact", ())) == (-1, 2),
        f"{BANK_MANIFEST_NAME}: phase span must be [-1, 2) around the contact frame",
        violations,
    )
    _require(
        tuple(protocol.get("context_window_relative_to_contact", ())) == (-4, 4),
        f"{BANK_MANIFEST_NAME}: context window must be [-4, 4) around the contact frame",
        violations,
    )
    recommendation = manifest.get("ttt_recommendation", {})
    _require(
        recommendation.get("source_top_k") == EXPECTED_SOURCE_TOP_K,
        f"{BANK_MANIFEST_NAME}: source_top_k must be {EXPECTED_SOURCE_TOP_K}",
        violations,
    )
    _require(
        recommendation.get("validation") == "related_heldout",
        f"{BANK_MANIFEST_NAME}: held-out validation must use related_heldout",
        violations,
    )

    expected_split = {
        "related_train": ("related", "train"),
        "related_heldout": ("related", "heldout"),
        "harmful": ("harmful", "train"),
        "irrelevant": ("irrelevant", "train"),
    }
    rows_by_id: dict[str, dict[str, Any]] = {}
    seen_episodes: dict[int, str] = {}
    for split_name, rows in items.items():
        if split_name not in expected_split:
            raise AuditError(f"{BANK_MANIFEST_NAME}: unexpected split {split_name!r}")
        category, split = expected_split[split_name]
        for row in rows:
            episode_index = row.get("episode_index")
            if not isinstance(episode_index, int) or isinstance(episode_index, bool):
                raise AuditError(f"{split_name}: episode_index must be an integer")
            if episode_index in seen_episodes:
                raise AuditError(
                    f"episode {episode_index} appears in both "
                    f"{seen_episodes[episode_index]} and {split_name}"
                )
            seen_episodes[episode_index] = split_name

            length = row.get("length")
            contact = row.get("contact_frame")
            _require(
                isinstance(length, int) and length > 0,
                f"episode {episode_index}: length must be a positive integer",
                violations,
            )
            _require(
                isinstance(contact, int) and 0 <= contact < length,
                f"episode {episode_index}: contact_frame {contact!r} outside [0, {length})",
                violations,
            )
            if not isinstance(length, int) or not isinstance(contact, int):
                continue
            _require(
                row.get("category") == category,
                f"episode {episode_index}: category {row.get('category')!r} != {category!r}",
                violations,
            )
            _require(
                row.get("split") == split,
                f"episode {episode_index}: split {row.get('split')!r} != {split!r}",
                violations,
            )
            _require(
                row.get("contact_quality") == "Primary",
                f"episode {episode_index}: contact_quality must be 'Primary'",
                violations,
            )
            _require(
                row.get("action_used_for_TTT") is False,
                f"episode {episode_index}: action_used_for_TTT must stay false",
                violations,
            )
            _require(
                row.get("fps") == 10,
                f"episode {episode_index}: fps {row.get('fps')!r} != 10",
                violations,
            )
            _require(
                tuple(row.get("phase_span", ())) == (max(0, contact - 1), min(length, contact + 2)),
                f"episode {episode_index}: phase_span {row.get('phase_span')!r} != "
                f"[{max(0, contact - 1)}, {min(length, contact + 2)})",
                violations,
            )
            if contact >= 4 and contact + 4 <= length:
                _require(
                    tuple(row.get("context_window", ())) == (contact - 4, contact + 4),
                    f"episode {episode_index}: context_window {row.get('context_window')!r} "
                    f"!= [{contact - 4}, {contact + 4})",
                    violations,
                )
            _require(
                list(row.get("camera_views", ())) == ["primary", "wrist"],
                f"episode {episode_index}: camera_views must be ['primary', 'wrist']",
                violations,
            )
            _require(
                row.get("num_context_frames") == DEFAULT_NUM_FRAMES,
                f"episode {episode_index}: num_context_frames must be "
                f"{DEFAULT_NUM_FRAMES}",
                violations,
            )

            for view in ("primary", "wrist"):
                relative = _expected_relative_path(category, split, episode_index, view)
                media = bank_dir / relative
                if not _require(media.is_file(), f"missing media file: {relative}", violations):
                    continue
                _require(
                    media.stat().st_size > 0,
                    f"empty media file: {relative}",
                    violations,
                )
                _require(
                    media.suffix.lower() == ".mp4",
                    f"media file must be MP4: {relative}",
                    violations,
                )
            rows_by_id[f"rh20t_{episode_index:06d}"] = row
    _require(
        len(seen_episodes) == EXPECTED_FULL_BANK,
        f"bank contains {len(seen_episodes)} unique episodes, expected {EXPECTED_FULL_BANK}",
        violations,
    )
    return rows_by_id


def _regenerate_artifacts(bank_dir: Path, violations: list[str]) -> dict[str, str]:
    """Re-run the manifest builder in a scratch copy and compare every output."""

    scratch = Path(tempfile.mkdtemp(prefix="robointer-bank-audit-"))
    try:
        shutil.copy2(bank_dir / BANK_MANIFEST_NAME, scratch / BANK_MANIFEST_NAME)
        outputs = rebuild_bank(scratch)
        # The builder also writes the harmful/irrelevant pools without returning
        # them, so compare every JSON artifact it produced, not only its return
        # value.
        produced = sorted(
            {path.name for path in outputs}
            | {path.name for path in scratch.glob("*.json")}
        )
        digests: dict[str, str] = {}
        for name in produced:
            regenerated = scratch / name
            committed = bank_dir / name
            if not committed.is_file():
                violations.append(f"missing committed artifact: {name}")
                continue
            digests[name] = hashlib.sha256(committed.read_bytes()).hexdigest()
            if regenerated.read_bytes() != committed.read_bytes():
                violations.append(
                    f"{name} is not reproducible from {BANK_MANIFEST_NAME} "
                    "(regenerated bytes differ)"
                )
        return digests
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _check_phase_manifest(
    bank_dir: Path, rows_by_id: Mapping[str, Mapping[str, Any]], violations: list[str]
) -> PhaseManifest:
    path = bank_dir / PHASE_MANIFEST_NAME
    if not path.is_file():
        raise AuditError(f"missing phase manifest: {path}")
    manifest = PhaseManifest.load(path)
    _require(
        len(manifest) == EXPECTED_FULL_BANK,
        f"{PHASE_MANIFEST_NAME}: {len(manifest)} videos, expected {EXPECTED_FULL_BANK}",
        violations,
    )
    _require(
        {video.video_id for video in manifest} == set(rows_by_id),
        f"{PHASE_MANIFEST_NAME}: video ids differ from {BANK_MANIFEST_NAME}",
        violations,
    )
    for video in manifest:
        row = rows_by_id.get(video.video_id)
        if row is None:
            violations.append(f"{video.video_id}: present in phase manifest only")
            continue
        episode_index = int(row["episode_index"])
        category = str(row["category"])
        split = str(row["split"])
        expected_path = _expected_relative_path(category, split, episode_index, "primary")
        _require(
            video.video_path == expected_path,
            f"{video.video_id}: video_path {video.video_path!r} != {expected_path!r}",
            violations,
        )
        _require(
            video.num_frames == row["length"],
            f"{video.video_id}: num_frames {video.num_frames} != length {row['length']}",
            violations,
        )
        _require(
            math.isclose(video.fps, float(row["fps"])),
            f"{video.video_id}: fps {video.fps} != {row['fps']}",
            violations,
        )
        _require(
            video.instruction == row["task"],
            f"{video.video_id}: instruction differs from the bank task string",
            violations,
        )
        _require(
            video.metadata.get("decoder") == "multi_view_opencv",
            f"{video.video_id}: metadata.decoder must be 'multi_view_opencv'",
            violations,
        )
        _require(
            list(video.metadata.get("required_views", ())) == ["primary", "wrist"],
            f"{video.video_id}: metadata.required_views must be ['primary', 'wrist']",
            violations,
        )
        spans = video.spans_for("contact")
        if not _require(
            len(spans) == 1, f"{video.video_id}: expected exactly one contact span", violations
        ):
            continue
        span = spans[0]
        contact = int(row["contact_frame"])
        _require(
            (span.start_frame, span.end_frame)
            == (max(0, contact - 1), min(video.num_frames, contact + 2)),
            f"{video.video_id}: contact span {span.start_frame, span.end_frame} != "
            f"derived [{max(0, contact - 1)}, {min(video.num_frames, contact + 2)})",
            violations,
        )
        _require(
            span.metadata.get("contact_frame") == contact,
            f"{video.video_id}: span metadata contact_frame mismatch",
            violations,
        )
        resolved = path.parent / video.video_path
        _require(
            resolved.is_file(),
            f"{video.video_id}: video_path does not resolve next to the manifest: {resolved}",
            violations,
        )
    return manifest


def _check_selections(
    bank_dir: Path,
    manifest: PhaseManifest,
    rows_by_id: Mapping[str, Mapping[str, Any]],
    violations: list[str],
) -> dict[str, tuple[str, ...]]:
    known = set(rows_by_id)
    loaded: dict[str, tuple[str, ...]] = {}
    for name in SELECTION_NAMES:
        path = bank_dir / name
        if not path.is_file():
            violations.append(f"missing selection file: {name}")
            continue
        payload = _load_json(path)
        records = payload.get("selections") if isinstance(payload, Mapping) else payload
        if not isinstance(records, list):
            violations.append(f"{name}: must contain a 'selections' list")
            continue
        ids: list[str] = []
        for record in records:
            if not isinstance(record, Mapping):
                violations.append(f"{name}: every selection must be an object")
                continue
            _require(
                record.get("phase_name") == "contact",
                f"{name}: selection phase_name must be 'contact'",
                violations,
            )
            _require(
                record.get("span_index") == 0,
                f"{name}: selection span_index must be 0",
                violations,
            )
            video_id = record.get("video_id")
            if not isinstance(video_id, str):
                violations.append(f"{name}: selection video_id must be a string")
                continue
            if video_id not in known:
                violations.append(f"{name}: unknown video_id {video_id!r}")
            if video_id in ids:
                violations.append(f"{name}: duplicate video_id {video_id!r}")
            ids.append(video_id)
            try:
                manifest[video_id]
            except KeyError:
                violations.append(f"{name}: video_id {video_id!r} missing from the manifest")
        loaded[name] = tuple(ids)
    if len(loaded) != len(SELECTION_NAMES):
        return loaded

    train = set(loaded["related_train_selections.json"])
    heldout = set(loaded["related_heldout_selections.json"])
    harmful = set(loaded["harmful_selections.json"])
    irrelevant = set(loaded["irrelevant_selections.json"])
    all_ids = loaded["all_150_contact_selections.json"]
    _require(
        len(loaded["related_train_selections.json"]) == EXPECTED_COUNTS["related_train"],
        "related_train_selections.json must contain 40 selections",
        violations,
    )
    _require(
        len(loaded["related_heldout_selections.json"]) == EXPECTED_COUNTS["related_heldout"],
        "related_heldout_selections.json must contain 10 selections",
        violations,
    )
    _require(
        len(loaded["harmful_selections.json"]) == EXPECTED_COUNTS["harmful"],
        "harmful_selections.json must contain 50 selections",
        violations,
    )
    _require(
        len(loaded["irrelevant_selections.json"]) == EXPECTED_COUNTS["irrelevant"],
        "irrelevant_selections.json must contain 50 selections",
        violations,
    )
    _require(
        not (train & heldout),
        "related train and held-out selections must not overlap",
        violations,
    )
    _require(
        not ((train | heldout) & (harmful | irrelevant)),
        "related selections must not overlap harmful/irrelevant pools",
        violations,
    )
    union = train | heldout | harmful | irrelevant
    _require(
        union == known,
        "the four category selection files must cover the whole bank exactly once",
        violations,
    )
    _require(
        list(all_ids) == list(loaded["related_train_selections.json"])
        + list(loaded["related_heldout_selections.json"])
        + list(loaded["harmful_selections.json"])
        + list(loaded["irrelevant_selections.json"]),
        "all_150_contact_selections.json must be the ordered concatenation of the four pools",
        violations,
    )
    related_train_ids = {f"rh20t_{int(row['episode_index']):06d}" for row in rows_by_id.values() if row["category"] == "related" and row["split"] == "train"}
    related_heldout_ids = {f"rh20t_{int(row['episode_index']):06d}" for row in rows_by_id.values() if row["category"] == "related" and row["split"] == "heldout"}
    _require(train == related_train_ids, "related_train selections must match the bank split", violations)
    _require(
        heldout == related_heldout_ids,
        "related_heldout selections must match the bank split",
        violations,
    )
    return loaded


def _check_windows(
    manifest: PhaseManifest,
    *,
    num_frames: int,
    tubelet_size: int,
    pre_context_frames: int,
    post_context_frames: int,
    drop_first_encoded_step: bool,
    violations: list[str],
) -> list[dict[str, Any]]:
    config = PhaseWindowConfig(
        num_frames=num_frames,
        pre_context_frames=pre_context_frames,
        post_context_frames=post_context_frames,
        mask_mode="hard",
        short_video_policy="error",
    )
    plans: list[dict[str, Any]] = []
    for video in manifest:
        plan = plan_phase_window(video, "contact", config, span_index=0)
        indices = plan.original_frame_indices
        _require(
            len(indices) == num_frames,
            f"{video.video_id}: planned {len(indices)} frames, expected {num_frames}",
            violations,
        )
        _require(
            len(set(indices)) == len(indices),
            f"{video.video_id}: planned frame indices repeat: {indices}",
            violations,
        )
        _require(
            all(0 <= index < video.num_frames for index in indices),
            f"{video.video_id}: planned indices exceed the source length",
            violations,
        )
        weights = plan.phase_frame_weights
        _require(
            any(weight > 0 for weight in weights),
            f"{video.video_id}: planned window contains no contact mass",
            violations,
        )
        span = video.spans_for("contact")[0]
        annotated_contact = span.metadata.get("contact_frame")
        if isinstance(annotated_contact, int):
            _require(
                annotated_contact in indices,
                f"{video.video_id}: the annotated contact frame {annotated_contact} is "
                "not sampled by the planned window",
                violations,
            )
        frame_mask = torch.tensor(weights, dtype=torch.float32).unsqueeze(0)
        token_mask = frame_mask_to_token_mask(
            frame_mask, tubelet_size, reduction="mean", strict=True
        )
        if drop_first_encoded_step:
            token_mask = token_mask[:, 1:]
        budget = float(token_mask.sum())
        _require(
            budget > 0,
            f"{video.video_id}: contact target disappears after tubelet alignment",
            violations,
        )
        contact_frames = [
            index for index, weight in zip(indices, weights) if weight > 0
        ]
        plans.append(
            {
                "video_id": video.video_id,
                "num_frames": video.num_frames,
                "contact_frame": annotated_contact,
                "contact_frame_sampled": annotated_contact in indices,
                "window_start": plan.window_start_frame,
                "window_end": plan.window_end_frame,
                "decoded_indices": list(indices),
                "contact_decoded_indices": contact_frames,
                "token_mask": token_mask.flatten().tolist(),
                "token_budget": budget,
                "symmetric_context": bool(
                    span.start_frame >= 4 and span.end_frame + 4 <= video.num_frames
                ),
            }
        )
    return plans


def _decode_planned_frames(
    bank_dir: Path,
    manifest: PhaseManifest,
    plans: Sequence[Mapping[str, Any]],
    *,
    num_frames: int,
    violations: list[str],
) -> dict[str, Any]:
    try:
        import cv2  # noqa: PLC0415 - optional dependency, imported only when decoding
        import numpy  # noqa: PLC0415 - optional dependency, imported only when decoding
    except ImportError as error:  # pragma: no cover - environment dependent
        raise AuditError(f"OpenCV and numpy are required for --decode: {error}") from error

    checked = 0
    view_pairs = 0
    duplicate_views: list[str] = []
    frame_count_mismatch: list[str] = []
    for plan in plans:
        video = manifest[str(plan["video_id"])]
        indices = tuple(int(index) for index in plan["decoded_indices"])
        decoded: dict[str, Any] = {}
        for view in ("primary", "wrist"):
            relative = Path(video.video_path).parent.parent / view / Path(video.video_path).name
            media = bank_dir / relative
            if not media.is_file():
                violations.append(f"{video.video_id}: missing {view} media {relative}")
                continue
            capture = cv2.VideoCapture(str(media))
            if not capture.isOpened():
                violations.append(f"{video.video_id}: unable to open {relative}")
                continue
            try:
                reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if reported > 0 and reported != video.num_frames:
                    frame_count_mismatch.append(
                        f"{video.video_id}/{view}: manifest {video.num_frames} frames, "
                        f"file reports {reported}"
                    )
                frames = []
                for index in indices:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = capture.read()
                    if not ok:
                        violations.append(
                            f"{video.video_id}/{view}: cannot decode frame {index}"
                        )
                        frames = []
                        break
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if frames:
                    decoded[view] = torch.from_numpy(numpy.stack(frames)).permute(
                        0, 3, 1, 2
                    )
                    _require(
                        decoded[view].shape[0] == num_frames,
                        f"{video.video_id}/{view}: decoded {decoded[view].shape[0]} frames",
                        violations,
                    )
                    checked += 1
            finally:
                capture.release()
        if set(decoded) == {"primary", "wrist"}:
            view_pairs += 1
            if torch.equal(decoded["primary"], decoded["wrist"]):
                duplicate_views.append(video.video_id)
    _require(
        not frame_count_mismatch,
        "decoded frame counts differ from the manifest: " + "; ".join(frame_count_mismatch[:5]),
        violations,
    )
    _require(
        not duplicate_views,
        "primary and wrist decode to identical pixels for: " + ", ".join(duplicate_views[:5]),
        violations,
    )
    return {
        "decoded_view_streams": checked,
        "paired_episodes": view_pairs,
        "frame_count_mismatches": len(frame_count_mismatch),
        "duplicate_view_pairs": len(duplicate_views),
    }


def audit_bank(
    bank_dir: Path,
    *,
    num_frames: int = DEFAULT_NUM_FRAMES,
    tubelet_size: int = DEFAULT_TUBELET_SIZE,
    pre_context_frames: int = DEFAULT_PRE_CONTEXT_FRAMES,
    post_context_frames: int = DEFAULT_POST_CONTEXT_FRAMES,
    drop_first_encoded_step: bool = True,
    decode: str = "none",
) -> dict[str, Any]:
    violations: list[str] = []
    rows_by_id = _check_bank_manifest(bank_dir, violations)
    artifact_digests = _regenerate_artifacts(bank_dir, violations)
    manifest = _check_phase_manifest(bank_dir, rows_by_id, violations)
    selections = _check_selections(bank_dir, manifest, rows_by_id, violations)
    plans = _check_windows(
        manifest,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        pre_context_frames=pre_context_frames,
        post_context_frames=post_context_frames,
        drop_first_encoded_step=drop_first_encoded_step,
        violations=violations,
    )
    decode_summary: dict[str, Any] = {}
    if decode == "planned":
        decode_summary = _decode_planned_frames(
            bank_dir, manifest, plans, num_frames=num_frames, violations=violations
        )
    budgets = [plan["token_budget"] for plan in plans]
    return {
        "bank_dir": str(bank_dir),
        "schema_version": 2,
        "passed": not violations,
        "violations": violations,
        "episode_count": len(rows_by_id),
        "category_counts": {
            name: len(ids) for name, ids in selections.items()
        }
        or None,
        "artifact_sha256": artifact_digests,
        "source_manifest_sha256": sha256_file(bank_dir / BANK_MANIFEST_NAME),
        "phase_manifest_sha256": sha256_file(bank_dir / PHASE_MANIFEST_NAME),
        "window_config": {
            "num_frames": num_frames,
            "pre_context_frames": pre_context_frames,
            "post_context_frames": post_context_frames,
            "tubelet_size": tubelet_size,
            "drop_first_encoded_step": drop_first_encoded_step,
        },
        "token_budget": {
            "min": min(budgets),
            "max": max(budgets),
            "distinct": sorted({round(value, 6) for value in budgets}),
        },
        "symmetric_context_episodes": sum(
            1 for plan in plans if plan["symmetric_context"]
        ),
        "decode": decode_summary,
        "plans": plans,
    }


def load_window_config(path: Path) -> dict[str, Any]:
    """Read the frozen MetaTTT window settings from the phase-video config."""

    import yaml  # noqa: PLC0415 - optional dependency

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    video = payload["datasets"]["video_data"]
    return {
        "num_frames": int(video["num_frames"]),
        "tubelet_size": int(video["tubelet_size"]),
        "pre_context_frames": int(video["pre_context_frames"]),
        "post_context_frames": int(video["post_context_frames"]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bank-dir",
        type=Path,
        default=repo_root / "robointer_contact_bank",
        help="directory holding contact_bank_manifest_v2.json and the media tree",
    )
    parser.add_argument(
        "--window-config",
        type=Path,
        default=repo_root / "configs" / "robointer_contact_v1.yaml",
        help="phase-video config the window settings are read from",
    )
    parser.add_argument("--num-frames", type=int, default=None)
    parser.add_argument("--tubelet-size", type=int, default=None)
    parser.add_argument("--pre-context-frames", type=int, default=None)
    parser.add_argument("--post-context-frames", type=int, default=None)
    parser.add_argument(
        "--keep-first-encoded-step",
        action="store_true",
        help="do not drop the first encoded temporal step (matches no trainer default)",
    )
    parser.add_argument(
        "--decode",
        choices=("none", "planned"),
        default="none",
        help="'planned' also decodes the planned frames of both views from every MP4",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    window = {
        "num_frames": DEFAULT_NUM_FRAMES,
        "tubelet_size": DEFAULT_TUBELET_SIZE,
        "pre_context_frames": DEFAULT_PRE_CONTEXT_FRAMES,
        "post_context_frames": DEFAULT_POST_CONTEXT_FRAMES,
    }
    window_source = "built-in default"
    if args.window_config is not None and args.window_config.is_file():
        window.update(load_window_config(args.window_config))
        window_source = str(args.window_config)
    for name in window:
        override = getattr(args, name)
        if override is not None:
            window[name] = override
            window_source = "command line override"
    for name in window:
        if window[name] <= 0:
            parser.error(f"{name} must be a positive integer")
    if window["num_frames"] % window["tubelet_size"]:
        parser.error("num_frames must be divisible by tubelet_size")

    report = audit_bank(
        args.bank_dir,
        **window,
        drop_first_encoded_step=not args.keep_first_encoded_step,
        decode=args.decode,
    )
    report["window_config_source"] = window_source
    summary = {key: value for key, value in report.items() if key != "plans"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"wrote {args.output}")
    if not report["passed"]:
        print(f"FAILED with {len(report['violations'])} violation(s)")
        for violation in report["violations"][:20]:
            print(f"  - {violation}")
        return 1
    print("bank audit passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
