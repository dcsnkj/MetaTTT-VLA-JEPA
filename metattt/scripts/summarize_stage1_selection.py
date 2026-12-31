"""Summarize a complete preregistered Stage 1 source-selection study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from metattt.evaluation.stage1_selection_study import (
    evaluate_stage1_selection_study,
)


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registration = _load(args.registration)
    outcome_attestation = _load(args.outcomes)
    if not isinstance(registration, dict):
        raise ValueError("registration must be a JSON object")
    if not isinstance(outcome_attestation, dict):
        raise ValueError("outcomes must be a launcher completion attestation")
    if (
        outcome_attestation.get("study_id") != registration.get("study_id")
        or outcome_attestation.get("registration_sha256")
        != registration.get("registration_sha256")
        or outcome_attestation.get("study_complete") is not True
        or outcome_attestation.get("paper_statistics_eligible") is not True
    ):
        raise ValueError("outcome attestation is incomplete or bound to another study")
    outcomes = outcome_attestation.get("outcomes")
    if not isinstance(outcomes, list):
        raise ValueError("outcome attestation must contain an outcomes list")
    summary = evaluate_stage1_selection_study(registration, outcomes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary.as_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0 if summary.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
