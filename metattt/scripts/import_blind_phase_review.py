"""Build an M3 phase-manifest candidate from completed blind-review labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metattt.evaluation import build_phase_manifest_from_blind_review


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary-view", default="agentview")
    parser.add_argument("--nominal-fps", type=float, default=20.0)
    parser.add_argument("--phase-confidence", type=float, default=0.5)
    parser.add_argument("--quality-score", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_phase_manifest_from_blind_review(
        args.bundle_dir,
        args.annotations,
        args.output,
        primary_view=args.primary_view,
        nominal_fps=args.nominal_fps,
        phase_confidence=args.phase_confidence,
        quality_score=args.quality_score,
    )
    print(json.dumps(result.as_dict(), indent=2))


if __name__ == "__main__":
    main()
