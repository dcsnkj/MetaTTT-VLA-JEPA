"""Build a public blind-review pack from a preregistered M5 rollout batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metattt.evaluation import build_blind_phase_review_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--reports-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--blind-salt", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_blind_phase_review_bundle(
        args.registration,
        reports_root=args.reports_root,
        output_dir=args.output_dir,
        blind_salt=args.blind_salt,
    )
    print(json.dumps(result.as_dict(), indent=2))


if __name__ == "__main__":
    main()
