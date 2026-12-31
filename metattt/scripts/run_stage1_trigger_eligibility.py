"""Outcome-blind trigger eligibility screen for fresh Stage 1 units.

Each job runs No-TTT only until the first accepted diagnosis.  The underlying
episode runner redacts task outcomes and executes no adaptation.  Eligibility
is determined solely by exact shift application and trigger occurrence.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Mapping

from metattt.evaluation.stage1_misleading import sha256_file


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def selected_gpu_ids(workers: int, raw_gpu_ids: str | None) -> tuple[int, ...]:
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    values = tuple(range(workers)) if raw_gpu_ids is None else tuple(
        int(value.strip()) for value in raw_gpu_ids.split(",")
    )
    if len(values) != workers or len(set(values)) != len(values):
        raise ValueError("gpu id count must equal workers and ids must be unique")
    if any(value < 0 or value > 7 for value in values):
        raise ValueError("gpu ids must be between 0 and 7")
    return values


def expand_jobs(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_jobs = plan.get("jobs")
    if isinstance(raw_jobs, list):
        return [dict(job) for job in raw_jobs]
    units = plan.get("candidate_units")
    shifts = plan.get("shifts")
    runtime = plan.get("runtime")
    if not isinstance(units, list) or not units:
        raise ValueError("candidate_units must be non-empty")
    if not isinstance(shifts, list) or not shifts:
        raise ValueError("shifts must be non-empty")
    if not isinstance(runtime, Mapping) or not isinstance(runtime.get("output_root"), str):
        raise ValueError("runtime.output_root is required before expanding jobs")
    jobs: list[dict[str, Any]] = []
    for shift in shifts:
        if not isinstance(shift, Mapping) or not isinstance(shift.get("shift_id"), str):
            raise ValueError("every shift requires a shift_id")
        for unit in units:
            if not isinstance(unit, Mapping) or not isinstance(unit.get("unit_key"), str):
                raise ValueError("every candidate unit requires a unit_key")
            job_id = f"{shift['shift_id']}--{unit['unit_key']}"
            jobs.append(
                {
                    "job_id": job_id,
                    "shift_id": shift["shift_id"],
                    "suite": unit["suite"],
                    "task_id": unit["task_id"],
                    "init_state_id": unit["init_state_id"],
                    "seed": unit["seed"],
                    "expected_phase": shift["expected_phase"],
                    "contact_perturbation": shift["contact_perturbation"],
                    "contact_perturbation_steps": shift["contact_perturbation_steps"],
                    "visual_shift_mode": shift["visual_shift_mode"],
                    "report": (
                        f"{runtime['output_root']}/{shift['shift_id']}/"
                        f"{unit['unit_key']}/report.json"
                    ),
                }
            )
    return jobs


def validate_plan(plan: Mapping[str, Any]) -> tuple[str, ...]:
    violations: list[str] = []
    if plan.get("schema_version") != 1:
        violations.append("schema_version must be 1")
    if plan.get("outcome_blind") is not True or plan.get("post_selected") is not False:
        violations.append("screen must be outcome-blind and not outcome-post-selected")
    if plan.get("paper_statistics_eligible") is not False:
        violations.append("screen itself cannot be paper statistics")
    if not isinstance(plan.get("study_id"), str) or not plan["study_id"]:
        violations.append("study_id is required")
    revision = plan.get("expected_project_revision")
    if not isinstance(revision, str) or len(revision) != 40:
        violations.append("expected_project_revision must be a full revision")
    minimum = plan.get("minimum_eligible_per_shift")
    if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum <= 0:
        violations.append("minimum_eligible_per_shift must be positive")
    runtime = plan.get("runtime")
    if not isinstance(runtime, Mapping):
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
        if runtime.get("max_policy_steps") != 120:
            violations.append("runtime.max_policy_steps must remain 120")
        if runtime.get("num_wait_steps") != 10:
            violations.append("runtime.num_wait_steps must remain 10")
    try:
        jobs = expand_jobs(plan)
    except (KeyError, TypeError, ValueError) as error:
        violations.append(f"jobs could not be expanded: {error}")
        return tuple(violations)
    ids: set[str] = set()
    reports: set[str] = set()
    environment_keys: set[tuple[Any, ...]] = set()
    counts: dict[str, int] = {}
    for index, job in enumerate(jobs):
        prefix = f"jobs[{index}]"
        if not isinstance(job, Mapping):
            violations.append(f"{prefix} must be an object")
            continue
        job_id = job.get("job_id")
        report = job.get("report")
        shift_id = job.get("shift_id")
        if not isinstance(job_id, str) or not job_id or job_id in ids:
            violations.append(f"{prefix}.job_id is invalid or duplicate")
        else:
            ids.add(job_id)
        if not isinstance(report, str) or not report or report in reports:
            violations.append(f"{prefix}.report is invalid or duplicate")
        else:
            reports.add(report)
        if not isinstance(shift_id, str) or not shift_id:
            violations.append(f"{prefix}.shift_id is required")
        else:
            counts[shift_id] = counts.get(shift_id, 0) + 1
        if job.get("suite") != "libero_spatial":
            violations.append(f"{prefix}.suite must be libero_spatial")
        for field in ("task_id", "init_state_id", "seed"):
            if not isinstance(job.get(field), int) or isinstance(job.get(field), bool):
                violations.append(f"{prefix}.{field} must be an integer")
        key = (
            shift_id,
            job.get("suite"),
            job.get("task_id"),
            job.get("init_state_id"),
            job.get("seed"),
        )
        if key in environment_keys:
            violations.append(f"{prefix} duplicates a shift/environment identity")
        environment_keys.add(key)
        if job.get("expected_phase") not in {"any", "manipulate"}:
            violations.append(f"{prefix}.expected_phase is unsupported")
        if job.get("contact_perturbation") not in {
            "none",
            "hold_open_after_contact_and_stable_grasp",
        }:
            violations.append(f"{prefix}.contact_perturbation is unsupported")
        if job.get("visual_shift_mode") not in {"none", "wrist_darken_76"}:
            violations.append(f"{prefix}.visual_shift_mode is unsupported")
    if isinstance(minimum, int) and any(value < minimum for value in counts.values()):
        violations.append("a shift has fewer candidates than its eligibility minimum")
    return tuple(violations)


def audit_report(
    report: Mapping[str, Any], job: Mapping[str, Any], revision: str
) -> tuple[str, ...]:
    violations: list[str] = []
    if report.get("run_kind") != "real_libero_trigger_eligibility_screen":
        violations.append("wrong run_kind")
    if report.get("project_revision") != revision:
        violations.append("project revision differs from plan")
    if report.get("condition") != "no_ttt":
        violations.append("screen must be no_ttt")
    environment = report.get("environment") or {}
    for field, expected in (
        ("suite", job["suite"]),
        ("task_id", job["task_id"]),
        ("init_state_id", job["init_state_id"]),
        ("seed", job["seed"]),
    ):
        if environment.get(field) != expected:
            violations.append(f"environment {field} differs from plan")
    trigger = report.get("trigger") or {}
    if trigger.get("required_expected_phase") != job["expected_phase"]:
        violations.append("expected phase differs from plan")
    triggered = trigger.get("triggered")
    if not isinstance(triggered, bool):
        violations.append("triggered must be boolean")
    if triggered != isinstance(trigger.get("policy_step"), int):
        violations.append("trigger step is inconsistent")
    if report.get("condition_plan") is not None or report.get("adaptation") is not None:
        violations.append("eligibility screen prepared or executed adaptation")
    runtime = report.get("runtime") or {}
    if runtime.get("trainable_parameter_count") != 0:
        violations.append("eligibility screen exposed trainable parameters")
    perturbation = runtime.get("contact_perturbation") or {}
    if perturbation.get("mode") != job["contact_perturbation"]:
        violations.append("contact perturbation mode differs from plan")
    if perturbation.get("configured_steps") != job["contact_perturbation_steps"]:
        violations.append("contact perturbation steps differ from plan")
    outcome = report.get("outcome") or {}
    if outcome.get("redacted_for_outcome_blind_screening") is not True:
        violations.append("outcome redaction attestation is missing")
    for field in (
        "success",
        "canonical_signal",
        "final_task_predicate",
        "final_reward",
        "final_done",
    ):
        if outcome.get(field) is not None:
            violations.append(f"outcome field {field} was not redacted")
    trace = report.get("trace")
    if not isinstance(trace, list):
        violations.append("trace is missing")
        trace = []
    forbidden = {"reward", "done", "task_predicate"}
    if any(forbidden.intersection(record) for record in trace if isinstance(record, Mapping)):
        violations.append("trace contains task outcome fields")
    policy = [record for record in trace if record.get("kind") == "policy"]
    if not policy:
        violations.append("policy trace is empty")
    for record in policy:
        visual = record.get("visual_shift") or {}
        if visual.get("mode") != job["visual_shift_mode"]:
            violations.append("visual shift mode differs from plan")
            break
        expected_applied = job["visual_shift_mode"] != "none"
        if visual.get("applied") is not expected_applied:
            violations.append("visual shift application differs from plan")
            break
    return tuple(violations)


def is_eligible(report: Mapping[str, Any], job: Mapping[str, Any]) -> bool:
    trigger = report.get("trigger") or {}
    if trigger.get("triggered") is not True:
        return False
    perturbation = (report.get("runtime") or {}).get("contact_perturbation") or {}
    if job["contact_perturbation"] == "none":
        return perturbation.get("applied_policy_steps") == []
    # A gated intervention is applicable exactly when its registered arming
    # precondition was observed.  This screen stops at the accepted diagnosis,
    # which is normally where the intervention starts, so the full registered
    # window cannot be observed here (the registered clean-room run is where
    # every applied step is recorded per policy step).  Requiring the whole
    # window would instead select units by how quickly the episode resolved,
    # which is outcome-dependent.
    armed = perturbation.get("source_contact_policy_step")
    return isinstance(armed, int) and not isinstance(armed, bool)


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
        raise RuntimeError("eligibility plan SHA-256 mismatch")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    violations = validate_plan(plan)
    if violations:
        raise ValueError("invalid eligibility plan: " + "; ".join(violations))
    revision = subprocess.check_output(
        ["git", "-C", str(exec_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != plan["expected_project_revision"]:
        raise RuntimeError("execution worktree revision differs from plan")
    if subprocess.check_output(
        ["git", "-C", str(exec_root), "status", "--short"], text=True
    ).strip():
        raise RuntimeError("execution worktree is not clean")
    runtime = plan["runtime"]
    output_root = (main_root / runtime["output_root"]).resolve()
    status_root = (main_root / runtime["status_root"]).resolve()
    libero_root = (main_root / runtime["libero_config_root"]).resolve()
    for path in (output_root, status_root, libero_root):
        if main_root not in path.parents:
            raise RuntimeError(f"runtime path escapes main root: {path}")
    if output_root.exists() or status_root.exists():
        raise FileExistsError("refusing to reuse eligibility output/status root")
    checkpoint = Path(runtime["checkpoint_path"]).expanduser().absolute()
    phase_bank = Path(runtime["phase_bank_dir"]).resolve(strict=True)
    runtime_config = (exec_root / runtime["runtime_config"]).resolve(strict=True)
    if not checkpoint.is_file() or not runtime_config.is_file():
        raise FileNotFoundError("checkpoint or runtime config is missing")
    expanded_jobs = expand_jobs(plan)
    jobs = [(job, (main_root / job["report"]).resolve()) for job in expanded_jobs]
    if any(output_root not in report.parents for _, report in jobs):
        raise RuntimeError("job report path escapes output root")
    if args.preflight_only:
        print(json.dumps({"preflight_passed": True, "jobs": len(jobs)}, indent=2))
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
        worker_root = main_root / ".runtime" / plan["study_id"] / f"worker-{gpu}"
        environment.update(
            {
                "CUDA_VISIBLE_DEVICES": str(gpu),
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
                "--expected-phase", job["expected_phase"],
                "--action-stats-key", runtime["action_stats_key"],
                "--contact-perturbation", job["contact_perturbation"],
                "--contact-perturbation-steps", str(job["contact_perturbation_steps"]),
                "--visual-shift-mode", job["visual_shift_mode"],
                "--device", "cuda:0",
                "--allow-no-trigger",
                "--trigger-eligibility-only",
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
            report = None
            guard_violations: tuple[str, ...] = ("runner produced no report",)
            if report_path.is_file():
                try:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    guard_violations = audit_report(report, job, revision)
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                    guard_violations = (
                        f"report audit raised {type(error).__name__}: {error}",
                    )
            exit_code = completed.returncode
            if exit_code == 0 and guard_violations:
                exit_code = 97
            if exit_code != 0:
                failed.set()
            eligible = bool(report is not None and not guard_violations and is_eligible(report, job))
            perturbation = ((report or {}).get("runtime") or {}).get(
                "contact_perturbation"
            ) or {}
            result = {
                "job_id": job["job_id"],
                "shift_id": job["shift_id"],
                "suite": job["suite"],
                "task_id": job["task_id"],
                "init_state_id": job["init_state_id"],
                "seed": job["seed"],
                "gpu": gpu,
                "exit_code": exit_code,
                "guard_violations": list(guard_violations),
                "eligible": eligible,
                "trigger_policy_step": None if report is None else (report.get("trigger") or {}).get("policy_step"),
                "armed_policy_step": perturbation.get("source_contact_policy_step"),
                "applied_steps_at_stop": len(perturbation.get("applied_policy_steps") or []),
                "report_sha256": sha256_file(report_path) if report_path.is_file() else None,
                "report": str(report_path),
                "log": str(log_path),
                "started_at_unix": started,
                "finished_at_unix": time.time(),
            }
            with lock:
                state["completed_jobs"] += 1
                state["failed_jobs"] += int(exit_code != 0)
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
    selected: dict[str, list[dict[str, Any]]] = {}
    if state["study_complete"]:
        for job in expanded_jobs:
            result = next(row for row in state["results"] if row["job_id"] == job["job_id"])
            if result["eligible"]:
                selected.setdefault(job["shift_id"], []).append(
                    {key: result[key] for key in (
                        "job_id", "shift_id", "suite", "task_id", "init_state_id",
                        "seed", "trigger_policy_step", "armed_policy_step",
                        "applied_steps_at_stop", "report_sha256"
                    )}
                )
        minimum = plan["minimum_eligible_per_shift"]
        selected = {shift: rows[:minimum] for shift, rows in selected.items()}
        required_shifts = {job["shift_id"] for job in expanded_jobs}
        eligibility_passed = all(len(selected.get(shift, [])) == minimum for shift in required_shifts)
        summary = {
            "schema_version": 1,
            "study_id": plan["study_id"],
            "plan_sha256": args.expected_plan_sha256,
            "execution_revision": revision,
            "outcome_blind": True,
            "paper_statistics_eligible": False,
            "selection_rule": "first N eligible jobs per shift in frozen plan order",
            "minimum_eligible_per_shift": minimum,
            "eligible_counts": {
                shift: sum(row["eligible"] and row["shift_id"] == shift for row in state["results"])
                for shift in sorted(required_shifts)
            },
            "selected_units": selected,
            "eligibility_passed": eligibility_passed,
        }
        atomic_json(output_root / "eligibility_summary.json", summary)
        state["eligibility_passed"] = eligibility_passed
    atomic_json(status_root / "status.json", state)
    if not state["study_complete"] or not state.get("eligibility_passed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
