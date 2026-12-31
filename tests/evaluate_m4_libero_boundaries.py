"""Evaluate the manually reviewed M4 LIBERO boundary fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metattt.evaluation import boundary_audit_to_dict, evaluate_boundary_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path("tests/fixtures/m4_libero_manual_boundary_audit_v1.json"),
    )
    parser.add_argument("--capture-root", type=Path, default=Path("."))
    parser.add_argument("--boundary-tolerance", type=int)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit = evaluate_boundary_audit(
        args.fixture,
        capture_root=args.capture_root,
        boundary_tolerance=args.boundary_tolerance,
    )
    serialized = json.dumps(boundary_audit_to_dict(audit), indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized, flush=True)


if __name__ == "__main__":
    main()
