"""Build deterministic instruction-stratified 10/20/40/50 video subsets."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_selections(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    selections = payload.get("selections")
    if not isinstance(selections, list) or not selections:
        raise ValueError(f"{path}: selections must be a non-empty list")
    return selections


def _instruction_map(manifest_path: Path) -> dict[str, str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest.get("videos")
    if not isinstance(rows, list):
        raise ValueError("v3 manifest must contain a videos list")
    return {row["video_id"]: row["instruction"] for row in rows}


def stratified_subset(
    selections: list[dict],
    instruction_by_video: dict[str, str],
    count: int,
) -> list[dict]:
    if count <= 0 or count > len(selections):
        raise ValueError(f"subset count {count} is outside 1..{len(selections)}")
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for selection in selections:
        video_id = selection["video_id"]
        if video_id not in instruction_by_video:
            raise ValueError(f"unknown video in manifest: {video_id}")
        groups.setdefault(instruction_by_video[video_id], []).append(selection)
    for rows in groups.values():
        rows.sort(key=lambda item: item["video_id"])
    selected: list[dict] = []
    while len(selected) < count:
        progressed = False
        for rows in groups.values():
            if not rows:
                continue
            selected.append(rows.pop(0))
            progressed = True
            if len(selected) == count:
                break
        if not progressed:
            raise RuntimeError("stratified selection exhausted before reaching count")
    return selected


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build(bank_dir: Path) -> dict[str, Path]:
    manifest_path = bank_dir / "rh20t_negative_phase_manifest_v3.json"
    instruction_by_video = _instruction_map(manifest_path)
    output_dir = bank_dir / "scales"
    output_dir.mkdir(parents=True, exist_ok=True)

    specs = (
        ("related", "related_train_selections_v3.json", (10, 20, 40)),
        ("harmful_contact", "harmful_selections_v3.json", (10, 20, 50)),
        (
            "harmful_noncontact",
            "harmful_noncontact_selections_v3.json",
            (10, 20, 50),
        ),
        (
            "irrelevant_noncontact",
            "irrelevant_selections_v3.json",
            (10, 20, 50),
        ),
    )
    outputs: dict[str, Path] = {}
    audit_rows = []
    for name, source_name, counts in specs:
        source_path = bank_dir / source_name
        source_rows = _read_selections(source_path)
        for count in counts:
            selected = stratified_subset(
                [dict(row) for row in source_rows],
                instruction_by_video,
                count,
            )
            output_name = f"{name}_n{count}_v3.json"
            output_path = output_dir / output_name
            _write_json(output_path, {"selections": selected})
            instruction_counts: dict[str, int] = {}
            for row in selected:
                instruction = instruction_by_video[row["video_id"]]
                instruction_counts[instruction] = instruction_counts.get(instruction, 0) + 1
            outputs[f"{name}_n{count}"] = output_path
            audit_rows.append(
                {
                    "name": name,
                    "count": count,
                    "phase_name": sorted({row["phase_name"] for row in selected}),
                    "video_ids": [row["video_id"] for row in selected],
                    "instruction_counts": instruction_counts,
                    "source_file": source_name,
                    "source_sha256": _sha256(source_path),
                    "output_sha256": _sha256(output_path),
                }
            )
    audit_path = output_dir / "scale_manifest_v3.json"
    _write_json(
        audit_path,
        {
            "schema_version": 3,
            "selection_rule": "instruction-stratified round-robin over source-file order",
            "related_max_reason": "related_train has 40 unique videos; related_heldout is reserved for validation",
            "subsets": audit_rows,
        },
    )
    outputs["audit"] = audit_path
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bank-dir",
        type=Path,
        default=Path("robointer_negative_bank_v3"),
    )
    args = parser.parse_args()
    for name, path in build(args.bank_dir).items():
        print(name, path)


if __name__ == "__main__":
    main()
