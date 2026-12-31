"""Create a new immutable M5 registration after an outcome-free infra failure."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from metattt.evaluation import (
    compute_m5_study_registration_sha256,
    compute_m5_unit_registration_sha256,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def registered_policy_report_paths(
    registration_path: Path, manifest: dict
) -> tuple[Path, ...]:
    """Resolve report paths using the registration file's documented base."""

    return tuple(
        (registration_path.parent / report).resolve()
        for unit in manifest["units"]
        for report in unit["reports"].values()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-registration", type=Path, required=True)
    parser.add_argument("--previous-status-snapshot", type=Path, required=True)
    parser.add_argument("--model-load-preflight", type=Path, required=True)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--registered-at", required=True)
    parser.add_argument("--expected-project-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite registration: {args.output}")
    datetime.fromisoformat(args.registered_at)

    previous_path = args.previous_registration.resolve(strict=True)
    snapshot_path = args.previous_status_snapshot.resolve(strict=True)
    preflight_path = args.model_load_preflight.resolve(strict=True)
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if (
        snapshot.get("total_jobs") != 50
        or snapshot.get("completed_jobs") != 50
        or snapshot.get("failed_jobs") != 50
    ):
        raise ValueError("previous run is not a complete 50-job infrastructure failure")
    existing_reports = tuple(
        path
        for path in registered_policy_report_paths(previous_path, previous)
        if path.is_file()
    )
    if existing_reports:
        raise ValueError("previous run produced policy reports; recovery is not outcome blind")
    if (
        preflight.get("run_kind") != "real_checkpoint_m5_model_load_preflight"
        or preflight.get("validation_passed") is not True
        or preflight.get("project_revision") != args.expected_project_revision
        or not isinstance((preflight.get("model") or {}).get("action_stats_key"), str)
        or not (preflight.get("model") or {}).get("action_stats_key")
    ):
        raise ValueError("strict model-load preflight is missing or revision-mismatched")

    manifest = deepcopy(previous)
    manifest["schema_version"] = 2
    manifest["study_id"] = args.study_id
    manifest["registration_id"] = args.study_id
    manifest["registered_at"] = args.registered_at
    manifest["expected_project_revision"] = args.expected_project_revision
    manifest["runtime_output_root"] = f".runtime/{args.study_id}"
    manifest["runtime_status_root"] = f".runtime/{args.study_id}_status"
    frozen = manifest["frozen_inputs"]
    frozen["execution_revision"] = args.expected_project_revision
    frozen["execution_checkout_policy"] = "strict_clean_revision_with_model_load_preflight"
    frozen["libero_config_root"] = f".runtime/{args.study_id}_libero_config"
    frozen["action_stats_key"] = preflight["model"]["action_stats_key"]
    frozen["model_load_preflight"] = {
        "report_path": str(preflight_path),
        "report_sha256": sha256_file(preflight_path),
    }
    prior_failures = list(manifest.pop("previous_infrastructure_invalid_runs", []))
    prior = manifest.pop("previous_infrastructure_invalid_run", None)
    if prior is not None:
        prior_failures.append(prior)
    prior_failures.append(
        {
            "registration_id": previous["registration_id"],
            "registration_sha256": previous["registration_sha256"],
            "status_snapshot_sha256": sha256_file(snapshot_path),
            "policy_report_count": 0,
            "observed_algorithm_outcomes": False,
            "reason": "launcher resolved the runtime checkpoint symlink and loaded the released config with stale absolute component paths",
            "disposition": "preserved_without_retry_or_result_reuse",
        }
    )
    manifest["previous_infrastructure_invalid_runs"] = prior_failures
    for unit in manifest["units"]:
        unit["registration_id"] = f"{args.study_id}-{unit['unit_id']}"
        unit["reports"] = {
            condition: f"../.runtime/{args.study_id}/{unit['unit_id']}/{condition}/report.json"
            for condition in manifest["conditions"]
        }
        unit["registration_sha256"] = compute_m5_unit_registration_sha256(unit)
    manifest["registration_sha256"] = compute_m5_study_registration_sha256(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"registration_sha256": manifest["registration_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
