"""Audit or materialize frozen Stage 1 source-video selection plans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from metattt.evaluation.stage1_selection import (
    audit_stage1_pool_manifest,
    build_stage1_selection_plan,
)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--minimum-distinct-shifts", type=int, required=True)
    parser.add_argument("--mixed-relevant", type=int, required=True)
    parser.add_argument("--mixed-irrelevant", type=int, required=True)
    parser.add_argument("--mixed-misleading", type=int, required=True)
    parser.add_argument("--shift-id")
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    args = _parser().parse_args()
    pool = _load_json(args.pool)
    mixed_counts = {
        "relevant": args.mixed_relevant,
        "irrelevant": args.mixed_irrelevant,
        "misleading": args.mixed_misleading,
    }
    audit = audit_stage1_pool_manifest(
        pool,
        k=args.k,
        mixed_counts=mixed_counts,
        minimum_distinct_shifts=args.minimum_distinct_shifts,
    )
    payload: dict[str, Any] = {"audit": audit.as_dict()}
    if args.shift_id is not None or args.random_seed is not None:
        if args.shift_id is None or args.random_seed is None:
            raise ValueError("--shift-id and --random-seed must be provided together")
        if audit.passed:
            payload["plan"] = build_stage1_selection_plan(
                pool,
                shift_id=args.shift_id,
                k=args.k,
                random_seed=args.random_seed,
                mixed_counts=mixed_counts,
                minimum_distinct_shifts=args.minimum_distinct_shifts,
            ).as_dict()
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    return 0 if audit.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
