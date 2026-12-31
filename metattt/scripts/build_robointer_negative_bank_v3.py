"""Build auditable v3 hard/easy negative pools from the frozen RH20T bank.

The v3 negative selections intentionally target a non-contact span.  The
original contact annotation remains in the manifest for provenance, but the
selection files used for training point only at the derived ``noncontact``
phase.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


NONCONTACT_CENTER_OFFSET = -16
NONCONTACT_LEFT = 2
NONCONTACT_RIGHT = 3


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _selection(video_id: str, phase_name: str) -> dict[str, object]:
    return {
        "video_id": video_id,
        "phase_name": phase_name,
        "span_index": 0,
        "retrieval_score": 0.0,
    }


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build(source_bank: Path, output_bank: Path) -> dict[str, Path]:
    source_manifest_path = source_bank / "contact_bank_manifest_v2.json"
    source = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source.get("schema_version") != 2:
        raise ValueError("expected the frozen v2 bank manifest")

    records: list[dict[str, object]] = []
    selections = {
        "related_train": [],
        "related_heldout": [],
        "harmful": [],
        "harmful_noncontact": [],
        "irrelevant": [],
    }
    noncontact_rows: list[dict[str, object]] = []
    for split_name, rows in source["items"].items():
        if split_name == "related_train":
            category, split = "related", "train"
        elif split_name == "related_heldout":
            category, split = "related", "heldout"
        else:
            category, split = split_name, "train"
        for row in rows:
            episode_id = int(row["episode_index"])
            length = int(row["length"])
            contact = int(row["contact_frame"])
            if not 0 <= contact < length:
                raise ValueError(f"invalid contact frame for episode {episode_id}")
            video_id = f"rh20t_{episode_id:06d}"
            relative_video = (
                f"{category}/{split}/primary/episode_{episode_id:06d}.mp4"
            )
            contact_start = max(0, contact - 1)
            contact_end = min(length, contact + 2)
            contact_selection_role = (
                "v3_training_target"
                if category == "harmful"
                else "original_contact_provenance_only"
            )
            phase_spans = [
                {
                    "phase_name": "contact",
                    "start_frame": contact_start,
                    "end_frame": contact_end,
                    "confidence": 1.0,
                    "metadata": {
                        "contact_frame": contact,
                        "primitive_skill": row.get("primitive_skill", ""),
                        "category": category,
                        "split": split,
                        "selection_role": contact_selection_role,
                    },
                }
            ]
            selected_phase = "contact"
            if category in {"harmful", "irrelevant"}:
                center = contact + NONCONTACT_CENTER_OFFSET
                start = center - NONCONTACT_LEFT
                end = center + NONCONTACT_RIGHT
                window_start = center - 4
                window_end = center + 4
                if start < 0 or end > length or window_start < 0 or window_end > length:
                    raise ValueError(
                        f"noncontact window falls outside episode {episode_id}"
                    )
                if start <= contact < end or window_start <= contact < window_end:
                    raise ValueError(
                        f"noncontact control overlaps contact for episode {episode_id}"
                    )
                noncontact_kind = (
                    "hard_negative_same_object_noncontact"
                    if category == "harmful"
                    else "easy_negative_unrelated_noncontact"
                )
                phase_spans.append(
                    {
                        "phase_name": "noncontact",
                        "start_frame": start,
                        "end_frame": end,
                        "confidence": 1.0,
                        "metadata": {
                            "contact_frame": contact,
                            "noncontact_center_frame": center,
                            "source_contact_frame": contact,
                            "target_center_offset": NONCONTACT_CENTER_OFFSET,
                            "negative_kind": noncontact_kind,
                            "category": category,
                            "split": split,
                            "selection_role": "v3_training_target",
                        },
                    }
                )
                if category == "irrelevant":
                    selected_phase = "noncontact"
                noncontact_rows.append(
                    {
                        "video_id": video_id,
                        "category": category,
                        "task": row["task"],
                        "contact_frame": contact,
                        "noncontact_span": [start, end],
                        "context_window": [window_start, window_end],
                        "negative_kind": noncontact_kind,
                    }
                )
            records.append(
                {
                    "video_id": video_id,
                    "video_path": relative_video,
                    "num_frames": length,
                    "fps": float(row.get("fps", 10.0)),
                    "instruction": str(row["task"]),
                    "phase_spans": phase_spans,
                    "source": "RoboInter-Data/RH20T",
                    "viewpoint": "multi_view",
                    "license_tag": "source_dataset",
                    "metadata": {
                        "decoder": "multi_view_opencv",
                        "required_views": ["primary", "wrist"],
                        "contact_frame": contact,
                        "primitive_skill": row.get("primitive_skill", ""),
                        "category": category,
                        "split": split,
                        "source_episode_index": episode_id,
                        "v3_selected_phase": selected_phase,
                    },
                }
            )
            selections[split_name].append(_selection(video_id, selected_phase))
            if category == "harmful":
                selections["harmful_noncontact"].append(
                    _selection(video_id, "noncontact")
                )

    output_bank.mkdir(parents=True, exist_ok=True)
    manifest_path = output_bank / "rh20t_negative_phase_manifest_v3.json"
    _write_json(manifest_path, {"videos": records})
    selection_paths: dict[str, Path] = {}
    for name, rows in selections.items():
        path = output_bank / f"{name}_selections_v3.json"
        _write_json(path, {"selections": rows})
        selection_paths[name] = path
    audit_path = output_bank / "negative_bank_v3_audit.json"
    _write_json(
        audit_path,
        {
            "schema_version": 3,
            "source_manifest": str(source_manifest_path),
            "source_manifest_sha256": _sha256(source_manifest_path),
            "noncontact_center_offset": NONCONTACT_CENTER_OFFSET,
            "noncontact_span_relative_to_contact": [
                NONCONTACT_CENTER_OFFSET - NONCONTACT_LEFT,
                NONCONTACT_CENTER_OFFSET + NONCONTACT_RIGHT,
            ],
            "negative_policy": {
                "harmful": "same-object contact with a behaviorally incompatible touch/push objective",
                "irrelevant": "different-task video with a non-contact target window",
                "harmful_noncontact": "strict secondary control using a same-object non-contact window",
            },
            "counts": {
                key: len(rows)
                for key, rows in selections.items()
            },
            "noncontact_rows": noncontact_rows,
        },
    )
    return {"manifest": manifest_path, "audit": audit_path, **selection_paths}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-bank",
        type=Path,
        default=Path("robointer_contact_bank"),
    )
    parser.add_argument(
        "--output-bank",
        type=Path,
        default=Path("robointer_negative_bank_v3"),
    )
    args = parser.parse_args()
    outputs = build(args.source_bank, args.output_bank)
    for name, path in outputs.items():
        print(name, path)


if __name__ == "__main__":
    main()
