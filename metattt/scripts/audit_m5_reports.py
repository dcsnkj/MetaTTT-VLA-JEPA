"""Audit five condition-locked real M5 JSON reports before comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metattt.evaluation import audit_m5_paired_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    audit = audit_m5_paired_reports(reports)
    payload = json.dumps(audit.as_dict(), indent=2) + "\n"
    if args.output is not None:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite existing audit: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if not audit.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
