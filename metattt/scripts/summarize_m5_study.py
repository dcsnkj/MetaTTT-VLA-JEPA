"""Validate and summarize a preregistered multi-unit M5 study manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from metattt.evaluation import M5_PAIRED_CONDITIONS, evaluate_m5_study


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _load_reports(manifest: dict[str, Any], manifest_path: Path) -> dict[str, list[dict[str, Any]]]:
    reports_by_unit: dict[str, list[dict[str, Any]]] = {}
    units = manifest.get("units")
    if not isinstance(units, list):
        return reports_by_unit
    for index, unit in enumerate(units):
        if not isinstance(unit, dict):
            continue
        unit_id = unit.get("unit_id")
        if not isinstance(unit_id, str) or not unit_id:
            unit_id = f"unit[{index}]"
        report_paths = unit.get("reports")
        if not isinstance(report_paths, dict):
            continue
        loaded: list[dict[str, Any]] = []
        for condition in M5_PAIRED_CONDITIONS:
            raw_path = report_paths.get(condition)
            if not isinstance(raw_path, str) or not raw_path:
                continue
            path = Path(raw_path)
            if not path.is_absolute():
                path = manifest_path.parent / path
            report = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise TypeError(f"report must contain a JSON object: {path}")
            if report.get("condition") != condition:
                raise ValueError(
                    f"report condition mismatch for {unit_id}/{condition}: {path}"
                )
            loaded.append(report)
        reports_by_unit[unit_id] = loaded
    return reports_by_unit


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("study manifest must contain a JSON object")
    reports_by_unit = _load_reports(manifest, args.manifest)
    summary = evaluate_m5_study(manifest, reports_by_unit)
    payload = json.dumps(summary.as_dict(), indent=2) + "\n"
    if args.output is not None:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite existing summary: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if not summary.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
