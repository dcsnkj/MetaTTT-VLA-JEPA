from __future__ import annotations

import argparse
import json
from pathlib import Path

from metattt.evaluation.stage1_relevance_review import (
    validate_stage1_relevance_review,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate completed Stage 1 relevance labels.")
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate_stage1_relevance_review(args.bundle_root, args.annotations)
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite validation report: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(args.output)
    print(encoded, end="")
    if not result["approved_for_pool_import"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
