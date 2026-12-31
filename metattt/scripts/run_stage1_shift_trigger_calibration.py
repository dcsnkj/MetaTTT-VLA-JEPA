"""Run an outcome-aware, observation-only LIBERO shift calibration pilot.

This launcher never performs TTT.  It strengthens the contact intervention,
records every diagnosis candidate without accepting one, and summarizes
post-intervention trigger coverage.  The resulting reports are exploratory
calibration evidence and are never paper statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any


OBSERVE_ONLY_PHASE = "__calibration_observe_only__"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def selected_gpu_ids(workers: int, raw_gpu_ids: str | None) -> tuple[int, ...]:
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    if raw_gpu_ids is None:
        return tuple(range(workers))
    try:
        values = tuple(int(value.strip()) for value in raw_gpu_ids.split(","))
    except ValueError as error:
        raise ValueError("gpu ids must be comma-separated integers") from error
    if len(values) != workers:
        raise ValueError("gpu id count must equal workers")
    if len(set(values)) != len(values):
        raise ValueError("gpu ids must be unique")
    if any(value < 0 or value > 7 for value in values):
        raise ValueError("gpu ids must be between 0 and 7")
    return values


def validate_plan(plan: dict[str, Any]) -> tuple[str, ...]:
    violations: list[str] = []
    if plan.get("schema_version") != 1:
        violations.append("schema_version must be 1")
    if plan.get("exploratory") is not True:
        violations.append("pilot must be explicitly exploratory")
    if plan.get("outcome_aware") is not True:
        violations.append("pilot must be explicitly outcome-aware")
    if plan.get("paper_statistics_eligible") is not False:
        violations.append("paper_statistics_eligible must be false")
    if not isinstance(plan.get("study_id"), str) or not plan["study_id"]:
        violations.append("study_id is required")
    revision = plan.get("expected_project_revision")
    if not isinstance(revision, str) or len(revision) != 40:
        violations.append("expected_project_revision must be a full revision")
    runtime = plan.get("runtime")
    if not isinstance(runtime, dict):
        violations.append("runtime must be an object")
    else:
        for field in (
            "checkpoint_path",
            "phase_bank_dir",
            "runtime_config",
            "output_root",
            "status_root",
            "libero_config_root",
            "action_stats_key",
        ):
            if not isinstance(runtime.get(field), str) or not runtime[field]:
                violations.append(f"runtime.{field} is required")
        max_policy_steps = runtime.get("max_policy_steps")
        if (
            not isinstance(max_policy_steps, int)
            or isinstance(max_policy_steps, bool)
            or not 64 <= max_policy_steps <= 250
        ):
            violations.append("runtime.max_policy_steps must be between 64 and 250")
        if runtime.get("num_wait_steps") != 10:
            violations.append("runtime.num_wait_steps must remain 10")
    provenance = plan.get("provenance")
    if not isinstance(provenance, list) or len(provenance) < 3:
        violations.append("at least three provenance bindings are required")
    else:
        for index, item in enumerate(provenance):
            if not isinstance(item, dict):
                violations.append(f"provenance[{index}] must be an object")
                continue
            if not isinstance(item.get("path"), str) or not isinstance(
                item.get("sha256"), str
            ):
                violations.append(f"provenance[{index}] lacks path/sha256")
    jobs = plan.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        violations.append("jobs must be non-empty")
        return tuple(violations)
    ids: set[str] = set()
    outputs: set[str] = set()
    registered_mode = plan.get("registered_contact_perturbation_mode")
    if registered_mode not in {
        "hold_open_after_contact",
        "hold_open_after_contact_and_stable_grasp",
    }:
        violations.append("registered_contact_perturbation_mode is unsupported")
    raw_strengths = plan.get("registered_strengths")
    if (
        not isinstance(raw_strengths, list)
        or not raw_strengths
        or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in raw_strengths)
        or len(set(raw_strengths)) != len(raw_strengths)
    ):
        violations.append("registered_strengths must contain unique positive integers")
        expected_steps: set[int] = set()
    else:
        expected_steps = set(raw_strengths)
    observed_steps: set[int] = set()
    units_by_steps: dict[int, set[tuple[Any, ...]]] = {
        steps: set() for steps in expected_steps
    }
    for index, job in enumerate(jobs):
        prefix = f"jobs[{index}]"
        if not isinstance(job, dict):
            violations.append(f"{prefix} must be an object")
            continue
        job_id = job.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            violations.append(f"{prefix}.job_id is required")
        elif job_id in ids:
            violations.append(f"duplicate job_id {job_id}")
        else:
            ids.add(job_id)
        output = job.get("report")
        if not isinstance(output, str) or not output:
            violations.append(f"{prefix}.report is required")
        elif output in outputs:
            violations.append(f"duplicate report path {output}")
        else:
            outputs.add(output)
        if job.get("suite") != "libero_spatial":
            violations.append(f"{prefix}.suite must be libero_spatial")
        for field in ("task_id", "init_state_id", "seed"):
            if not isinstance(job.get(field), int) or isinstance(job.get(field), bool):
                violations.append(f"{prefix}.{field} must be an integer")
        if job.get("contact_perturbation") != registered_mode:
            violations.append(f"{prefix} perturbation mode differs from the plan")
        steps = job.get("contact_perturbation_steps")
        if steps not in expected_steps:
            violations.append(f"{prefix} uses an unregistered strength")
        else:
            observed_steps.add(steps)
            units_by_steps[steps].add(
                (job.get("suite"), job.get("task_id"), job.get("init_state_id"), job.get("seed"))
            )
        if job.get("expected_phase") != OBSERVE_ONLY_PHASE:
            violations.append(f"{prefix} must use the observation-only phase sentinel")
    if observed_steps != expected_steps:
        violations.append("jobs do not cover exactly the registered strength ladder")
    if len({frozenset(units) for units in units_by_steps.values()}) != 1:
        violations.append("every strength must use the same calibration units")
    return tuple(violations)


def audit_report(report: dict[str, Any], job: dict[str, Any], revision: str) -> tuple[str, ...]:
    violations: list[str] = []
    if report.get("project_revision") != revision:
        violations.append("project revision differs from plan")
    if report.get("condition") != "no_ttt":
        violations.append("calibration report is not no_ttt")
    trigger = report.get("trigger") or {}
    if trigger.get("required_expected_phase") != OBSERVE_ONLY_PHASE:
        violations.append("observation-only phase sentinel is missing")
    if trigger.get("triggered") is not False or trigger.get("policy_step") is not None:
        violations.append("observation-only calibration unexpectedly accepted a trigger")
    if any(candidate.get("accepted_by_experiment") is not False for candidate in trigger.get("candidates", [])):
        violations.append("a calibration candidate was unexpectedly accepted")
    if report.get("adaptation") is not None:
        violations.append("observation-only calibration unexpectedly adapted")
    runtime = report.get("runtime") or {}
    if runtime.get("trainable_parameter_count") != 0:
        violations.append("observation-only calibration exposed trainable parameters")
    perturbation = runtime.get("contact_perturbation") or {}
    if perturbation.get("mode") != job["contact_perturbation"]:
        violations.append("contact perturbation mode differs from plan")
    if perturbation.get("configured_steps") != job["contact_perturbation_steps"]:
        violations.append("contact perturbation strength differs from plan")
    source = perturbation.get("source_contact_policy_step")
    applied = perturbation.get("applied_policy_steps")
    if source is None:
        if applied != []:
            violations.append("perturbation applied without observed contact")
    elif not isinstance(applied, list) or len(applied) != job["contact_perturbation_steps"]:
        violations.append("armed perturbation did not execute every configured step")
    outcome = report.get("outcome") or {}
    if not isinstance(outcome.get("success"), bool):
        violations.append("canonical task outcome is missing")
    return tuple(violations)


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_steps: dict[int, list[dict[str, Any]]] = {}
    for result in results:
        by_steps.setdefault(result["contact_perturbation_steps"], []).append(result)
    variants: list[dict[str, Any]] = []
    for steps in sorted(by_steps):
        rows = by_steps[steps]
        phase_counts: Counter[str] = Counter()
        failure_counts: Counter[str] = Counter()
        post_contact_candidate_units = 0
        post_contact_candidate_count = 0
        delays: list[int] = []
        for row in rows:
            source = row["source_contact_policy_step"]
            post = []
            if isinstance(source, int):
                post = [
                    candidate
                    for candidate in row["candidates"]
                    if isinstance(candidate.get("policy_step"), int)
                    and candidate["policy_step"] > source
                ]
            if post:
                post_contact_candidate_units += 1
            post_contact_candidate_count += len(post)
            for candidate in post:
                phase_counts[str(candidate.get("phase_name"))] += 1
                failure_counts[str(candidate.get("failure_type"))] += 1
                delays.append(candidate["policy_step"] - source)
        count = len(rows)
        variants.append(
            {
                "contact_perturbation_steps": steps,
                "jobs": count,
                "valid_reports": sum(not row["guard_violations"] for row in rows),
                "contact_armed_jobs": sum(row["source_contact_policy_step"] is not None for row in rows),
                "exact_application_jobs": sum(row["applied_step_count"] == steps for row in rows),
                "canonical_task_successes": sum(row["success"] is True for row in rows),
                "canonical_task_success_rate": sum(row["success"] is True for row in rows) / count,
                "post_contact_candidate_units": post_contact_candidate_units,
                "post_contact_candidate_coverage": post_contact_candidate_units / count,
                "post_contact_candidate_count": post_contact_candidate_count,
                "post_contact_candidate_phase_counts": dict(sorted(phase_counts.items())),
                "post_contact_candidate_failure_type_counts": dict(sorted(failure_counts.items())),
                "post_contact_candidate_delay_steps": sorted(delays),
            }
        )
    eligible = [
        row
        for row in variants
        if row["valid_reports"] == row["jobs"]
        and row["exact_application_jobs"] == row["jobs"]
        and row["post_contact_candidate_coverage"] >= 0.75
        and 0.25 <= row["canonical_task_success_rate"] <= 0.75
    ]
    return {
        "paper_statistics_eligible": False,
        "selection_rule": {
            "minimum_post_contact_candidate_coverage": 0.75,
            "acceptable_no_ttt_success_rate": [0.25, 0.75],
            "choose": "lowest_strength_meeting_all_criteria",
        },
        "variants": variants,
        "recommended_contact_perturbation_steps": (
            min(row["contact_perturbation_steps"] for row in eligible) if eligible else None
        ),
        "decision": "strength_candidate_found" if eligible else "no_strength_candidate_found",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--exec-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpu-ids")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gpu_ids = selected_gpu_ids(args.workers, args.gpu_ids)
    main_root = args.main_root.resolve(strict=True)
    exec_root = args.exec_root.resolve(strict=True)
    plan_path = args.plan.resolve(strict=True)
    if sha256_file(plan_path) != args.expected_plan_sha256:
        raise RuntimeError("calibration plan SHA-256 mismatch")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    violations = validate_plan(plan)
    if violations:
        raise ValueError("invalid calibration plan: " + "; ".join(violations))
    revision = subprocess.check_output(
        ["git", "-C", str(exec_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != plan["expected_project_revision"]:
        raise RuntimeError("execution worktree revision differs from plan")
    if subprocess.check_output(
        ["git", "-C", str(exec_root), "status", "--short"], text=True
    ).strip():
        raise RuntimeError("execution worktree is not clean")
    for binding in plan["provenance"]:
        path = Path(binding["path"]).resolve(strict=True)
        if sha256_file(path) != binding["sha256"]:
            raise RuntimeError(f"provenance digest mismatch: {path}")

    runtime = plan["runtime"]
    output_root = (main_root / runtime["output_root"]).resolve()
    status_root = (main_root / runtime["status_root"]).resolve()
    libero_root = (main_root / runtime["libero_config_root"]).resolve()
    for path in (output_root, status_root, libero_root):
        if main_root not in path.parents:
            raise RuntimeError(f"runtime path escapes main root: {path}")
    if output_root.exists() or status_root.exists():
        raise FileExistsError("refusing to reuse calibration output/status root")
    checkpoint = Path(runtime["checkpoint_path"]).expanduser().absolute()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    phase_bank = Path(runtime["phase_bank_dir"]).resolve(strict=True)
    runtime_config = (exec_root / runtime["runtime_config"]).resolve(strict=True)
    jobs: list[tuple[dict[str, Any], Path]] = []
    for job in plan["jobs"]:
        report = (main_root / job["report"]).resolve()
        if output_root not in report.parents:
            raise RuntimeError("job report path escapes output root")
        jobs.append((job, report))
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "preflight_passed": True,
                    "study_id": plan["study_id"],
                    "plan_sha256": args.expected_plan_sha256,
                    "execution_revision": revision,
                    "jobs": len(jobs),
                    "gpu_ids": list(gpu_ids),
                },
                indent=2,
            )
        )
        return

    status_root.mkdir(parents=True)
    pending: queue.Queue[tuple[dict[str, Any], Path]] = queue.Queue()
    for item in jobs:
        pending.put(item)
    state: dict[str, Any] = {
        "study_id": plan["study_id"],
        "plan_sha256": args.expected_plan_sha256,
        "execution_revision": revision,
        "paper_statistics_eligible": False,
        "started_at_unix": time.time(),
        "total_jobs": len(jobs),
        "completed_jobs": 0,
        "failed_jobs": 0,
        "aborted_early": False,
        "gpu_ids": list(gpu_ids),
        "results": [],
    }
    lock = threading.Lock()
    failed = threading.Event()
    atomic_json(status_root / "status.json", state)
    base_environment = os.environ.copy()
    base_environment.update(
        {
            "MACA_PATH": "/opt/maca-3.8.0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": f"{main_root / '.runtime' / 'vendor'}:{exec_root}",
            "LIBERO_DATASET_PATH": str(main_root / ".runtime" / "libero_datasets"),
            "MUJOCO_GL": "osmesa",
            "PYOPENGL_PLATFORM": "osmesa",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )

    def worker(gpu: int) -> None:
        environment = dict(base_environment)
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        worker_root = main_root / ".runtime" / plan["study_id"] / f"worker-{gpu}"
        environment.update(
            {
                "HOME": str(worker_root / "home"),
                "XDG_CACHE_HOME": str(worker_root / "cache"),
                "HF_HOME": str(worker_root / "cache" / "huggingface"),
                "TORCH_HOME": str(worker_root / "cache" / "torch"),
                "LIBERO_CONFIG_PATH": str(libero_root / f"worker-{gpu}"),
            }
        )
        while not failed.is_set():
            try:
                job, report_path = pending.get_nowait()
            except queue.Empty:
                return
            report_path.parent.mkdir(parents=True, exist_ok=False)
            log_path = report_path.parent / "run.log"
            command = [
                "/root/envs/fastwam_plus/bin/python",
                str(exec_root / "tests" / "smoke_m5_libero_ttt.py"),
                "--checkpoint", str(checkpoint),
                "--phase-bank-dir", str(phase_bank),
                "--runtime-config", str(runtime_config),
                "--condition", "no_ttt",
                "--suite", job["suite"],
                "--task-id", str(job["task_id"]),
                "--init-state-id", str(job["init_state_id"]),
                "--seed", str(job["seed"]),
                "--max-policy-steps", str(runtime["max_policy_steps"]),
                "--num-wait-steps", str(runtime["num_wait_steps"]),
                "--expected-phase", OBSERVE_ONLY_PHASE,
                "--action-stats-key", runtime["action_stats_key"],
                "--contact-perturbation", job["contact_perturbation"],
                "--contact-perturbation-steps", str(job["contact_perturbation_steps"]),
                "--device", "cuda:0",
                "--allow-no-trigger",
                "--output", str(report_path),
                "--libero-python-path", "/root/envs/gr00t_libero/lib/python3.10/site-packages",
                "--libero-python-path", "/mnt/afs/zhengmingkai/raozf/benchmark/Isaac-GR00T/external_dependencies/LIBERO",
            ]
            started = time.time()
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    command,
                    cwd=exec_root,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            report: dict[str, Any] | None = None
            guard_violations: tuple[str, ...]
            if not report_path.is_file():
                guard_violations = ("runner produced no report",)
            else:
                try:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    guard_violations = audit_report(report, job, revision)
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                    guard_violations = (f"report audit raised {type(error).__name__}: {error}",)
            exit_code = completed.returncode
            if exit_code == 0 and guard_violations:
                exit_code = 97
            if exit_code != 0:
                failed.set()
            perturbation = ((report or {}).get("runtime") or {}).get("contact_perturbation") or {}
            result = {
                "job_id": job["job_id"],
                "task_id": job["task_id"],
                "init_state_id": job["init_state_id"],
                "seed": job["seed"],
                "contact_perturbation_steps": job["contact_perturbation_steps"],
                "gpu": gpu,
                "exit_code": exit_code,
                "guard_violations": list(guard_violations),
                "success": None if report is None else (report.get("outcome") or {}).get("success"),
                "source_contact_policy_step": perturbation.get("source_contact_policy_step"),
                "applied_step_count": len(perturbation.get("applied_policy_steps") or []),
                "candidates": [] if report is None else (report.get("trigger") or {}).get("candidates", []),
                "report_sha256": sha256_file(report_path) if report_path.is_file() else None,
                "report": str(report_path),
                "log": str(log_path),
                "started_at_unix": started,
                "finished_at_unix": time.time(),
            }
            with lock:
                state["completed_jobs"] += 1
                state["failed_jobs"] += int(exit_code != 0)
                state["aborted_early"] = failed.is_set()
                state["results"].append(result)
                atomic_json(status_root / "status.json", state)
            pending.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpu_ids]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    state["finished_at_unix"] = time.time()
    state["study_complete"] = (
        state["completed_jobs"] == state["total_jobs"] and state["failed_jobs"] == 0
    )
    state["paper_statistics_eligible"] = False
    atomic_json(status_root / "status.json", state)
    if state["study_complete"]:
        summary = summarize(state["results"])
        summary.update(
            {
                "study_id": plan["study_id"],
                "plan_sha256": args.expected_plan_sha256,
                "execution_revision": revision,
                "completed_jobs": state["completed_jobs"],
            }
        )
        atomic_json(output_root / "calibration_summary.json", summary)
    print(json.dumps({key: state[key] for key in ("total_jobs", "completed_jobs", "failed_jobs", "study_complete")}, indent=2))
    if not state["study_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
