from __future__ import annotations

import argparse
import json
from pathlib import Path

from metattt.evaluation.stage1_registration import build_stage1_registration


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the paper-ready Stage 1 study.")
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--phase-manifest", type=Path, required=True)
    parser.add_argument("--shift-catalog", type=Path, required=True)
    parser.add_argument("--unit-template", type=Path, required=True)
    parser.add_argument("--model-load-preflight", type=Path, required=True)
    parser.add_argument("--shift-preflight", type=Path, required=True)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--registered-at", required=True)
    parser.add_argument("--expected-project-revision", required=True)
    parser.add_argument("--random-seed", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite registration: {args.output}")
    seeds = {}
    for item in args.random_seed:
        shift_id, value = item.rsplit("=", 1)
        seeds[shift_id] = int(value)
    registration = build_stage1_registration(
        args.pool,
        args.phase_manifest,
        args.shift_catalog,
        args.unit_template,
        args.model_load_preflight,
        args.shift_preflight,
        study_id=args.study_id,
        registered_at=args.registered_at,
        expected_project_revision=args.expected_project_revision,
        random_seeds_by_shift=seeds,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(registration, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"registration_sha256": registration["registration_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
