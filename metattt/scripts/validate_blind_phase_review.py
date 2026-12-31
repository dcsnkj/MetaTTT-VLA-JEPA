"""Validate completed blind phase annotations before phase-bank import."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metattt.evaluation import validate_blind_phase_review_annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = validate_blind_phase_review_annotations(
        args.bundle_dir,
        args.annotations,
    )
    print(json.dumps(result.as_dict(), indent=2))


if __name__ == "__main__":
    main()
