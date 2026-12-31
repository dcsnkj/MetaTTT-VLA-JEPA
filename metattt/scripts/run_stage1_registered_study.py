"""Run a frozen Stage 1 six-condition study on real LIBERO.

The launcher is intentionally separate from the M5 five-condition study.  It
uses the already validated LIBERO rollout runtime, but supplies exact source
video IDs from a content-addressed Stage 1 registration and never performs an
online retrieval decision.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from metattt.evaluation.stage1_misleading import sha256_file
from metattt.evaluation.stage1_registration import validate_stage1_registration
from metattt.evaluation.stage1_selection import STAGE1_SELECTION_CONDITIONS
from metattt.evaluation.stage1_shifts import shift_by_id


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _logical_checkpoint_path(path: str | Path) -> Path:
    """Return an absolute checkpoint path without resolving its config context."""

    checkpoint = Path(path).expanduser().absolute()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def selected_gpu_ids(workers: int, gpu_ids: str | None) -> tuple[int, ...]:
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    if gpu_ids is None:
        return tuple(range(workers))
    try:
        selected = tuple(int(value.strip()) for value in gpu_ids.split(","))
    except ValueError as error:
        raise ValueError("gpu ids must be comma-separated integers") from error
    if len(selected) != workers:
        raise ValueError("gpu id count must equal workers")
    if len(set(selected)) != len(selected):
        raise ValueError("gpu ids must be unique")
    if any(gpu < 0 or gpu > 7 for gpu in selected):
        raise ValueError("gpu ids must be between 0 and 7")
    return selected


def validate_stage1_report(
    report: dict,
    *,
    registration: dict,
    unit: dict,
    condition: str,
) -> tuple[str, ...]:
    """Reject engineering-success reports that did not execute the frozen study."""

    violations: list[str] = []
    binding = report.get("stage1_registration") or {}
    runtime_report = report.get("runtime") or {}
    trigger = report.get("trigger") or {}
    condition_plan = report.get("condition_plan") or {}
    plan = registration["plans"][unit["shift_id"]]
    expected_train_ids = list(plan["selections"][condition])
    expected_validation_ids = list(plan["validation_video_ids"])
    expected_adapts = condition != "no_ttt"

    expected_scalars = (
        ("run_kind", report.get("run_kind"), "real_libero_stage1_source_selection"),
        ("project_revision", report.get("project_revision"), registration["expected_project_revision"]),
        ("condition", report.get("condition"), condition),
        ("study_id", binding.get("study_id"), registration["study_id"]),
        ("registration_sha256", binding.get("registration_sha256"), registration["registration_sha256"]),
        ("unit_id", binding.get("unit_id"), unit["unit_id"]),
        ("shift_id", binding.get("shift_id"), unit["shift_id"]),
        ("plan_sha256", binding.get("plan_sha256"), unit["plan_sha256"]),
        ("pool_manifest_sha256", binding.get("pool_manifest_sha256"), registration["pool_manifest_sha256"]),
        ("action_stats_key", (report.get("checkpoint") or {}).get("action_stats_key"), registration["runtime"]["action_stats_key"]),
    )
    for name, actual, expected in expected_scalars:
        if actual != expected:
            violations.append(f"{name} differs from registration")
    if trigger.get("triggered") is not True:
        violations.append("expected diagnosis did not trigger")
    if not isinstance(trigger.get("policy_step"), int):
        violations.append("trigger policy step is missing")
    if condition_plan.get("condition") != condition:
        violations.append("condition plan names a different condition")
    if condition_plan.get("adapts") is not expected_adapts:
        violations.append("condition plan adaptation flag is wrong")
    if condition_plan.get("train_video_ids") != expected_train_ids:
        violations.append("training video IDs differ from the frozen plan")
    if condition_plan.get("validation_video_ids") != expected_validation_ids:
        violations.append("validation video IDs differ from the frozen plan")
    if condition_plan.get("plan_sha256") != unit["plan_sha256"]:
        violations.append("condition plan digest differs from registration")
    if condition_plan.get("pool_manifest_sha256") != registration["pool_manifest_sha256"]:
        violations.append("condition plan pool digest differs from registration")
    if not condition_plan.get("validation_token_mass_by_video") or any(
        value <= 0 for value in condition_plan.get("validation_token_mass_by_video", [])
    ):
        violations.append("held-out validation token mass is empty or non-positive")
    outcome = report.get("outcome") or {}
    if not isinstance(outcome.get("success"), bool):
        violations.append("canonical success outcome is missing")

    adaptation = report.get("adaptation")
    if not expected_adapts:
        if adaptation is not None:
            violations.append("no_ttt unexpectedly contains an adaptation transaction")
        if runtime_report.get("trainable_parameter_count") != 0:
            violations.append("no_ttt unexpectedly exposed trainable parameters")
    else:
        if not condition_plan.get("train_token_mass_by_video") or any(
            value <= 0 for value in condition_plan.get("train_token_mass_by_video", [])
        ):
            violations.append("training token mass is empty or non-positive")
        if not isinstance(runtime_report.get("trainable_parameter_count"), int) or runtime_report.get(
            "trainable_parameter_count", 0
        ) <= 0:
            violations.append("adapting condition exposed no trainable parameters")
        transaction = (adaptation or {}).get("transaction") or {}
        steps = (transaction.get("step_summary") or {}).get("steps")
        if not isinstance(steps, list) or len(steps) != registration["runtime"]["update_steps"]:
            violations.append("adaptation did not execute the frozen number of optimizer steps")
        committed = transaction.get("committed") is True
        rolled_back = transaction.get("rolled_back") is True
        if committed == rolled_back:
            violations.append("adaptation transaction must commit xor rollback")
        discarded = runtime_report.get("action_chunk_discarded_after_commit") is True
        if committed != discarded:
            violations.append("post-adaptation action-chunk handling is inconsistent")
    return tuple(violations)


def _pre_adaptation_prefix(report: dict, trigger_step: int) -> list[dict]:
    fields = (
        "policy_step",
        "normalized_action",
        "unnormalized_action",
        "policy_simulator_action",
        "simulator_action",
        "phase",
        "phase_confidence",
        "should_adapt",
        "target_contact",
        "stable_grasp",
        "object_speed",
        "eef_object_distance",
        "inference_step",
        "inference_seed",
        "chunk_offset",
        "contact_perturbation",
        "visual_shift",
    )
    return [
        {field: record.get(field) for field in fields}
        for record in report.get("trace", [])
        if record.get("kind") == "policy"
        and isinstance(record.get("policy_step"), int)
        and record["policy_step"] <= trigger_step
    ]


def validate_stage1_unit_reports(reports: list[dict]) -> tuple[str, ...]:
    """Require all six paired runs to be identical through the TTT trigger."""

    violations: list[str] = []
    by_condition = {report.get("condition"): report for report in reports}
    if set(by_condition) != set(STAGE1_SELECTION_CONDITIONS) or len(reports) != len(
        STAGE1_SELECTION_CONDITIONS
    ):
        return ("paired unit does not contain exactly one report per condition",)
    reference = by_condition["no_ttt"]
    trigger_step = (reference.get("trigger") or {}).get("policy_step")
    if not isinstance(trigger_step, int):
        return ("paired no_ttt report has no trigger step",)
    reference_prefix = _pre_adaptation_prefix(reference, trigger_step)
    reference_environment = reference.get("environment")
    reference_shift = (reference.get("stage1_registration") or {}).get("shift")
    for condition in STAGE1_SELECTION_CONDITIONS:
        report = by_condition[condition]
        if (report.get("trigger") or {}).get("policy_step") != trigger_step:
            violations.append(f"{condition}: trigger step differs within paired unit")
        if report.get("environment") != reference_environment:
            violations.append(f"{condition}: environment identity differs within paired unit")
        if (report.get("stage1_registration") or {}).get("shift") != reference_shift:
            violations.append(f"{condition}: shift identity differs within paired unit")
        if _pre_adaptation_prefix(report, trigger_step) != reference_prefix:
            violations.append(
                f"{condition}: pre-adaptation rollout differs within paired unit"
            )
    return tuple(violations)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--exec-root", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--expected-registration-file-sha256", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpu-ids")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gpu_ids = selected_gpu_ids(args.workers, args.gpu_ids)
    main_root = args.main_root.resolve(strict=True)
    exec_root = args.exec_root.resolve(strict=True)
    registration_path = args.registration.resolve(strict=True)
    if sha256_file(registration_path) != args.expected_registration_file_sha256:
        raise RuntimeError("registration file SHA-256 mismatch")
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    violations = validate_stage1_registration(registration)
    if violations:
        raise ValueError("invalid Stage 1 registration: " + "; ".join(violations))
    revision = subprocess.check_output(
        ["git", "-C", str(exec_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != registration["expected_project_revision"]:
        raise RuntimeError("execution worktree revision differs from registration")
    if subprocess.check_output(
        ["git", "-C", str(exec_root), "status", "--short"], text=True
    ).strip():
        raise RuntimeError("execution worktree is not clean")

    for path_field, digest_field in (
        ("pool_manifest_path", "pool_file_sha256"),
        ("phase_manifest_path", "phase_manifest_sha256"),
        ("unit_template_path", "unit_template_sha256"),
        ("model_load_preflight_path", "model_load_preflight_sha256"),
        ("shift_preflight_path", "shift_preflight_sha256"),
    ):
        path = Path(registration[path_field]).resolve(strict=True)
        if sha256_file(path) != registration[digest_field]:
            raise RuntimeError(f"{path_field} digest mismatch")
    shift_catalog_path = Path(registration["shift_catalog_path"]).resolve(strict=True)
    shift_catalog = json.loads(shift_catalog_path.read_text(encoding="utf-8"))

    runtime = registration["runtime"]
    output_root = (main_root / runtime["runtime_output_root"]).resolve()
    status_root = (main_root / runtime["runtime_status_root"]).resolve()
    libero_root = (main_root / runtime["libero_config_root"]).resolve()
    for path in (output_root, status_root, libero_root):
        if main_root not in path.parents:
            raise RuntimeError(f"runtime path escapes project root: {path}")
    if output_root.exists() or status_root.exists():
        raise FileExistsError("refusing to reuse Stage 1 output/status root")

    jobs: list[tuple[dict, str, Path]] = []
    for unit in registration["units"]:
        for condition in STAGE1_SELECTION_CONDITIONS:
            report = (main_root / unit["reports"][condition]).resolve()
            if output_root not in report.parents:
                raise RuntimeError("registered report path escapes output root")
            jobs.append((unit, condition, report))
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "preflight_passed": True,
                    "study_id": registration["study_id"],
                    "registration_sha256": registration["registration_sha256"],
                    "execution_revision": revision,
                    "shift_count": len(registration["plans"]),
                    "unit_count": len(registration["units"]),
                    "condition_count": len(STAGE1_SELECTION_CONDITIONS),
                    "job_count": len(jobs),
                    "worker_count": args.workers,
                    "gpu_ids": list(gpu_ids),
                },
                indent=2,
            )
        )
        return

    status_root.mkdir(parents=True)
    pending: queue.Queue[tuple[dict, str, Path]] = queue.Queue()
    for job in jobs:
        pending.put(job)
    state = {
        "study_id": registration["study_id"],
        "registration_sha256": registration["registration_sha256"],
        "registration_file_sha256": args.expected_registration_file_sha256,
        "execution_revision": revision,
        "started_at_unix": time.time(),
        "total_jobs": len(jobs),
        "completed_jobs": 0,
        "failed_jobs": 0,
        "scientific_guard_passed_jobs": 0,
        "aborted_early": False,
        "gpu_ids": list(gpu_ids),
        "results": [],
    }
    state_lock = threading.Lock()
    failure_event = threading.Event()
    _atomic_json(status_root / "status.json", state)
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
    phase_bank_dir = Path(registration["phase_manifest_path"]).resolve(strict=True).parent
    # Keep the logical checkpoint path.  The project-owned runtime checkpoint
    # is a symlink whose parent config.yaml replaces stale released-model paths;
    # resolving it before from_pretrained silently selects the wrong config.
    checkpoint = _logical_checkpoint_path(runtime["checkpoint_path"])
    runtime_config = (exec_root / runtime["runtime_config"]).resolve(strict=True)
    checkpoint_identity = registration["checkpoint_identity"]
    checkpoint_config = Path(checkpoint_identity["config_path"]).resolve(strict=True)
    if (
        str(checkpoint) != checkpoint_identity["path"]
        or str(checkpoint.resolve(strict=True)) != checkpoint_identity["realpath"]
        or checkpoint.resolve(strict=True).stat().st_size != checkpoint_identity["bytes"]
        or sha256_file(checkpoint_config) != checkpoint_identity["config_sha256"]
        or str(runtime_config) != registration["runtime_config_identity"]["path"]
        or sha256_file(runtime_config)
        != registration["runtime_config_identity"]["sha256"]
    ):
        raise RuntimeError("frozen checkpoint/runtime config identity changed")

    def worker(gpu: int) -> None:
        environment = dict(base_environment)
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        worker_root = main_root / ".runtime" / registration["study_id"] / f"worker-{gpu}"
        environment.update(
            {
                "HOME": str(worker_root / "home"),
                "XDG_CACHE_HOME": str(worker_root / "cache"),
                "HF_HOME": str(worker_root / "cache" / "huggingface"),
                "TORCH_HOME": str(worker_root / "cache" / "torch"),
                "LIBERO_CONFIG_PATH": str(libero_root / f"worker-{gpu}"),
            }
        )
        while True:
            if failure_event.is_set():
                return
            try:
                unit, condition, report_path = pending.get_nowait()
            except queue.Empty:
                return
            report_path.parent.mkdir(parents=True, exist_ok=False)
            log_path = report_path.parent / "run.log"
            shift = shift_by_id(shift_catalog, unit["shift_id"])
            command = [
                "/root/envs/fastwam_plus/bin/python",
                str(exec_root / "tests" / "smoke_m5_libero_ttt.py"),
                "--checkpoint",
                str(checkpoint),
                "--phase-bank-dir",
                str(phase_bank_dir),
                "--phase-manifest",
                str(Path(registration["phase_manifest_path"]).resolve(strict=True)),
                "--runtime-config",
                str(runtime_config),
                "--stage1-registration",
                str(registration_path),
                "--stage1-unit-id",
                unit["unit_id"],
                "--condition",
                condition,
                "--suite",
                unit["suite"],
                "--task-id",
                str(unit["task_id"]),
                "--init-state-id",
                str(unit["init_state_id"]),
                "--seed",
                str(unit["action_seed"]),
                "--max-policy-steps",
                str(runtime["max_policy_steps"]),
                "--num-wait-steps",
                str(runtime["num_wait_steps"]),
                "--query-frames",
                str(runtime["num_frames"]),
                "--pre-context-frames",
                str(runtime["pre_context_frames"]),
                "--post-context-frames",
                str(runtime["post_context_frames"]),
                "--expected-phase",
                shift["expected_phase"],
                "--update-steps",
                str(runtime["update_steps"]),
                "--learning-rate",
                str(runtime["learning_rate"]),
                "--action-stats-key",
                runtime["action_stats_key"],
                "--contact-perturbation",
                shift["contact_action_perturbation"]["mode"],
                "--contact-perturbation-steps",
                str(shift["contact_action_perturbation"]["steps"]),
                "--device",
                "cuda:0",
                "--output",
                str(report_path),
                "--libero-python-path",
                "/root/envs/gr00t_libero/lib/python3.10/site-packages",
                "--libero-python-path",
                "/mnt/afs/zhengmingkai/raozf/benchmark/Isaac-GR00T/external_dependencies/LIBERO",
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
            exit_code = completed.returncode
            report: dict | None = None
            guard_violations: tuple[str, ...]
            if not report_path.is_file():
                guard_violations = ("runner produced no report",)
            else:
                try:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    guard_violations = validate_stage1_report(
                        report,
                        registration=registration,
                        unit=unit,
                        condition=condition,
                    )
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                    guard_violations = (f"report validation raised {type(error).__name__}: {error}",)
            if exit_code == 0 and guard_violations:
                exit_code = 97
            if exit_code != 0:
                failure_event.set()
            (report_path.parent / "exit_code").write_text(
                f"{exit_code}\n", encoding="utf-8"
            )
            result = {
                "unit_id": unit["unit_id"],
                "shift_id": unit["shift_id"],
                "condition": condition,
                "gpu": gpu,
                "exit_code": exit_code,
                "scientific_guard_passed": not guard_violations,
                "scientific_guard_violations": list(guard_violations),
                "success": (
                    None if report is None else (report.get("outcome") or {}).get("success")
                ),
                "trigger_policy_step": (
                    None if report is None else (report.get("trigger") or {}).get("policy_step")
                ),
                "ttt_optimizer_steps": (
                    None
                    if report is None
                    else (
                        0
                        if condition == "no_ttt"
                        else len(
                            ((((report.get("adaptation") or {}).get("transaction") or {}).get("step_summary") or {}).get("steps") or [])
                        )
                    )
                ),
                "report_sha256": (
                    sha256_file(report_path) if report_path.is_file() else None
                ),
                "started_at_unix": started,
                "finished_at_unix": time.time(),
                "report": str(report_path),
                "log": str(log_path),
            }
            with state_lock:
                state["completed_jobs"] += 1
                state["failed_jobs"] += int(exit_code != 0)
                state["scientific_guard_passed_jobs"] += int(not guard_violations)
                state["aborted_early"] = failure_event.is_set()
                state["results"].append(result)
                _atomic_json(status_root / "status.json", state)
            pending.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpu_ids]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    paired_guard_violations: list[str] = []
    if state["completed_jobs"] == state["total_jobs"] and state["failed_jobs"] == 0:
        for unit in registration["units"]:
            unit_reports = [
                json.loads(Path(result["report"]).read_text(encoding="utf-8"))
                for result in state["results"]
                if result["unit_id"] == unit["unit_id"]
            ]
            for violation in validate_stage1_unit_reports(unit_reports):
                paired_guard_violations.append(f"{unit['unit_id']}: {violation}")
    state["paired_guard_violations"] = paired_guard_violations
    if paired_guard_violations:
        state["failed_jobs"] += 1
        failure_event.set()
    state["finished_at_unix"] = time.time()
    state["study_complete"] = (
        state["completed_jobs"] == state["total_jobs"]
        and state["failed_jobs"] == 0
        and state["scientific_guard_passed_jobs"] == state["total_jobs"]
    )
    state["paper_statistics_eligible"] = state["study_complete"]
    if state["study_complete"]:
        outcomes = [
            {
                "unit_id": result["unit_id"],
                "shift_id": result["shift_id"],
                "condition": result["condition"],
                "success": result["success"],
                "plan_sha256": next(
                    unit["plan_sha256"]
                    for unit in registration["units"]
                    if unit["unit_id"] == result["unit_id"]
                ),
                "pool_manifest_sha256": registration["pool_manifest_sha256"],
                "report_sha256": result["report_sha256"],
                "scientific_guard_passed": result["scientific_guard_passed"],
                "trigger_policy_step": result["trigger_policy_step"],
                "ttt_optimizer_steps": result["ttt_optimizer_steps"],
            }
            for result in state["results"]
        ]
        outcomes.sort(key=lambda row: (row["unit_id"], row["condition"]))
        _atomic_json(
            status_root / "outcomes.json",
            {
                "schema_version": 1,
                "study_id": registration["study_id"],
                "registration_sha256": registration["registration_sha256"],
                "study_complete": True,
                "paper_statistics_eligible": True,
                "outcomes": outcomes,
            },
        )
    _atomic_json(status_root / "status.json", state)
    raise SystemExit(1 if state["failed_jobs"] else 0)


if __name__ == "__main__":
    main()
