from __future__ import annotations

import argparse
import json
from pathlib import Path

from metattt.evaluation.stage1_relevance_review import (
    build_stage1_relevance_review_bundle,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a blind Stage 1 relevance review bundle.")
    parser.add_argument("--phase-manifest", type=Path, required=True)
    parser.add_argument("--shift-catalog", type=Path, required=True)
    parser.add_argument("--validation-map", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    validation = json.loads(args.validation_map.read_text(encoding="utf-8"))
    result = build_stage1_relevance_review_bundle(
        args.phase_manifest,
        args.shift_catalog,
        args.output_root,
        validation_video_ids_by_shift=validation,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
