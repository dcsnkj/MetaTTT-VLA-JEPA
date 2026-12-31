"""Check whether a real RoboCasa environment can be launched safely."""

from __future__ import annotations

import argparse
import json

from metattt.evaluation.robocasa_preflight import check_robocasa_runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robocasa-root", required=True)
    return parser.parse_args()


def main() -> None:
    result = check_robocasa_runtime(parse_args().robocasa_root)
    print(json.dumps(result.as_dict(), indent=2))
    if not result.ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
