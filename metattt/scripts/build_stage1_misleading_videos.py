from __future__ import annotations

import argparse
import json
from pathlib import Path

from metattt.evaluation.stage1_misleading import build_temporal_reverse_pool_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build auditable time-reversed Stage 1 candidate videos."
    )
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-video-id", action="append", default=[])
    args = parser.parse_args()
    result = build_temporal_reverse_pool_manifest(
        args.source_manifest,
        args.output_root,
        source_video_ids=args.source_video_id or None,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
