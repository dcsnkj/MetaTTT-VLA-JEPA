"""Prepare one worker-scoped LIBERO config and prove import is non-interactive."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from metattt.evaluation.libero_config import prepare_libero_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--libero-python-path", action="append", type=Path, required=True)
    args = parser.parse_args()

    dependency_roots = [path.resolve(strict=True) for path in args.libero_python_path]
    for path in dependency_roots:
        value = str(path)
        if value not in sys.path:
            sys.path.append(value)
    os.environ["LIBERO_CONFIG_PATH"] = str(args.config_root.resolve())
    config_file = prepare_libero_config(
        dependency_roots=dependency_roots,
        config_root=args.config_root,
        dataset_root=args.dataset_root,
    )

    from libero.libero import benchmark

    print(
        json.dumps(
            {
                "config_file": str(config_file),
                "imported": benchmark.__name__,
                "stdin_isatty": sys.stdin.isatty(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
