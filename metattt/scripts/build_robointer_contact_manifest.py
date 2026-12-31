"""Convert the bank while preserving its frozen, cross-platform CRLF byte format."""

from __future__ import annotations

import json
from pathlib import Path


def _selection(video_id: str) -> dict[str, object]:
    return {"video_id": video_id, "phase_name": "contact", "span_index": 0, "retrieval_score": 0.0}


def build(bank_dir: Path) -> tuple[Path, Path, Path, Path]:
    source = json.loads((bank_dir / "contact_bank_manifest_v2.json").read_text(encoding="utf-8"))
    records: list[dict[str, object]] = []
    selections: dict[str, list[dict[str, object]]] = {
        "related_train": [],
        "related_heldout": [],
        "harmful": [],
        "irrelevant": [],
    }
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
            phase_start = max(0, contact - 1)
            phase_end = min(length, contact + 2)
            relative_video = (
                f"{category}/{split}/primary/episode_{episode_id:06d}.mp4"
            )
            records.append({
                "video_id": f"rh20t_{episode_id:06d}",
                "video_path": relative_video,
                "num_frames": length,
                "fps": float(row.get("fps", 10.0)),
                "instruction": str(row["task"]),
                "phase_spans": [{
                    "phase_name": "contact",
                    "start_frame": phase_start,
                    "end_frame": phase_end,
                    "confidence": 1.0,
                    "metadata": {
                        "contact_frame": contact,
                        "primitive_skill": row.get("primitive_skill", ""),
                        "category": category,
                        "split": split,
                    },
                }],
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
                },
            })
            selections[split_name].append(_selection(f"rh20t_{episode_id:06d}"))
    manifest_path = bank_dir / "rh20t_contact_phase_manifest.json"
    manifest_path.write_text(
        json.dumps({"videos": records}, indent=2, ensure_ascii=False),
        encoding="utf-8", newline="\r\n",
    )
    for name, rows in selections.items():
        path = bank_dir / f"{name}_selections.json"
        path.write_text(
            json.dumps({"selections": rows}, indent=2, ensure_ascii=False),
            encoding="utf-8", newline="\r\n",
        )
    all_path = bank_dir / "all_150_contact_selections.json"
    all_path.write_text(
        json.dumps(
            {"selections": [item for rows in selections.values() for item in rows]},
            indent=2,
        ),
        encoding="utf-8", newline="\r\n",
    )
    return (
        manifest_path,
        bank_dir / "related_train_selections.json",
        bank_dir / "related_heldout_selections.json",
        all_path,
    )


def main() -> None:
    bank = Path(__file__).resolve().parents[2] / "robointer_contact_bank"
    outputs = build(bank)
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
