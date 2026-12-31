"""Check whether the current Python can launch multi-GPU DeepSpeed TTT safely."""

from __future__ import annotations

import argparse
import json

from metattt.evaluation.deepspeed_preflight import check_deepspeed_runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--required-gpus", type=int, default=2)
    parser.add_argument("--compiler-timeout-seconds", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = check_deepspeed_runtime(
        required_gpu_count=args.required_gpus,
        compiler_timeout_seconds=args.compiler_timeout_seconds,
    )
    print(json.dumps(result.as_dict(), indent=2))
    if not result.ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
