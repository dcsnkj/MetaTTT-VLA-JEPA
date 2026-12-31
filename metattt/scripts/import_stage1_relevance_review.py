from __future__ import annotations

import argparse
import json
from pathlib import Path

from metattt.evaluation.stage1_relevance_review import import_stage1_relevance_review


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and import blind relevance labels.")
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-pool", type=Path, required=True)
    parser.add_argument("--pool-id", required=True)
    args = parser.parse_args()
    result = import_stage1_relevance_review(
        args.bundle_root,
        args.annotations,
        args.output_pool,
        pool_id=args.pool_id,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
