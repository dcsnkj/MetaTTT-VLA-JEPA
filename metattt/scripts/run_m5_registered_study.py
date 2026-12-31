from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path


CONDITIONS = (
    "no_ttt",
    "correct_phase",
    "full_video",
    "wrong_phase",
    "same_count_random",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--exec-root", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--expected-registration-file-sha256", required=True)
    parser.add_argument("--expected-study-registration-sha256", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpu-ids")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def registered_phase_manifest(bank_dir: Path, metadata: dict) -> Path:
    """Select a manifest by the frozen digest, not by a legacy-only filename."""

    name = metadata.get("manifest_file")
    if name is not None and (
        not isinstance(name, str) or name in {"", ".", ".."}
        or "/" in name or "\\" in name or Path(name).name != name
    ):
        raise ValueError("manifest_file must be a filename inside the phase bank")
    names = (name,) if name else ("manifest.json", "rh20t_contact_phase_manifest.json")
    matches = [
        bank_dir / candidate for candidate in names
        if (bank_dir / candidate).is_file()
        and sha256_file(bank_dir / candidate) == metadata["manifest_sha256"]
    ]
    if len(matches) != 1:
        raise RuntimeError("phase-bank manifest digest mismatch or ambiguous manifest")
    return matches[0]


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def logical_checkpoint_path(path: str | Path) -> Path:
    """Preserve the runtime checkpoint's parent configuration context."""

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


def main() -> None:
    args = parse_args()
    main_root = args.main_root.resolve(strict=True)
    exec_root = args.exec_root.resolve(strict=True)
    registration_path = args.registration.resolve(strict=True)
    gpu_ids = selected_gpu_ids(args.workers, args.gpu_ids)
    if sha256_file(registration_path) != args.expected_registration_file_sha256:
        raise RuntimeError("registration file SHA-256 mismatch")

    sys.path.insert(0, str(exec_root))
    from metattt.evaluation import (  # noqa: PLC0415
        compute_m5_study_registration_sha256,
        compute_m5_unit_registration_sha256,
    )

    manifest = json.loads(registration_path.read_text(encoding="utf-8"))
    if manifest["registration_sha256"] != args.expected_study_registration_sha256:
        raise RuntimeError("unexpected study registration digest")
    if manifest["registration_sha256"] != compute_m5_study_registration_sha256(
        manifest
    ):
        raise RuntimeError("study registration content changed")
    for unit in manifest["units"]:
        if unit["registration_sha256"] != compute_m5_unit_registration_sha256(unit):
            raise RuntimeError(f"unit registration content changed: {unit['unit_id']}")

    revision = subprocess.check_output(
        ["git", "-C", str(exec_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != manifest["expected_project_revision"]:
        raise RuntimeError("execution worktree revision differs from registration")
    if subprocess.check_output(
        ["git", "-C", str(exec_root), "status", "--short"], text=True
    ).strip():
        raise RuntimeError("execution worktree is not clean")

    frozen = manifest["frozen_inputs"]
    phase_bank = (registration_path.parent / manifest["phase_bank"]["directory"]).resolve()
    checkpoint = logical_checkpoint_path(frozen["checkpoint_path"])
    runtime_config = (exec_root / frozen["runtime_config"]).resolve(strict=True)
    phase_manifest = registered_phase_manifest(phase_bank, manifest["phase_bank"])
    if sha256_file(phase_bank / "phase_embeddings.pt") != manifest["phase_bank"][
        "embeddings_sha256"
    ]:
        raise RuntimeError("phase-bank embedding digest mismatch")
    if sha256_file(runtime_config) != frozen["runtime_config_sha256"]:
        raise RuntimeError("runtime config digest mismatch")
    preflight_binding = frozen.get("model_load_preflight")
    if not isinstance(preflight_binding, dict):
        raise RuntimeError("registration lacks strict model-load preflight binding")
    preflight_path = Path(preflight_binding["report_path"]).resolve(strict=True)
    if sha256_file(preflight_path) != preflight_binding["report_sha256"]:
        raise RuntimeError("model-load preflight report digest mismatch")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    checkpoint_identity = preflight.get("checkpoint") or {}
    runtime_identity = preflight.get("runtime_config") or {}
    model_identity = preflight.get("model") or {}
    if (
        preflight.get("run_kind") != "real_checkpoint_m5_model_load_preflight"
        or preflight.get("validation_passed") is not True
        or preflight.get("project_revision") != revision
        or checkpoint_identity.get("path") != str(checkpoint)
        or checkpoint_identity.get("realpath") != str(checkpoint.resolve(strict=True))
        or checkpoint_identity.get("bytes") != checkpoint.resolve(strict=True).stat().st_size
        or sha256_file(Path(checkpoint_identity["config_path"]).resolve(strict=True))
        != checkpoint_identity.get("config_sha256")
        or runtime_identity.get("path") != str(runtime_config)
        or runtime_identity.get("sha256") != sha256_file(runtime_config)
        or model_identity.get("action_stats_key") != frozen.get("action_stats_key")
    ):
        raise RuntimeError("strict model-load preflight identity differs from execution")

    output_root = (main_root / manifest["runtime_output_root"]).resolve()
    status_root = (main_root / manifest["runtime_status_root"]).resolve()
    libero_config_root = (main_root / manifest["frozen_inputs"]["libero_config_root"]).resolve()
    for runtime_path in (output_root, status_root, libero_config_root):
        if main_root not in runtime_path.parents:
            raise RuntimeError(f"runtime path escapes project root: {runtime_path}")
    if output_root.exists():
        raise FileExistsError(f"refusing to reuse output root: {output_root}")
    if status_root.exists():
        raise FileExistsError(f"refusing to reuse status root: {status_root}")

    registered_jobs: list[tuple[dict, str, Path]] = []
    for unit in manifest["units"]:
        for condition in CONDITIONS:
            report_path = (registration_path.parent / unit["reports"][condition]).resolve()
            if output_root not in report_path.parents:
                raise RuntimeError(f"report escapes registered output root: {report_path}")
            registered_jobs.append((unit, condition, report_path))
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "preflight_passed": True,
                    "study_id": manifest["study_id"],
                    "execution_revision": revision,
                    "job_count": len(registered_jobs),
                    "worker_count": args.workers,
                    "gpu_ids": list(gpu_ids),
                    "output_root": str(output_root),
                },
                indent=2,
            )
        )
        return

    status_root.mkdir(parents=True)
    jobs: queue.Queue[tuple[dict, str, Path]] = queue.Queue()
    for job in registered_jobs:
        jobs.put(job)

    state = {
        "study_id": manifest["study_id"],
        "registration_sha256": manifest["registration_sha256"],
        "registration_file_sha256": args.expected_registration_file_sha256,
        "execution_revision": revision,
        "started_at_unix": time.time(),
        "total_jobs": jobs.qsize(),
        "completed_jobs": 0,
        "failed_jobs": 0,
        "gpu_ids": list(gpu_ids),
        "results": [],
    }
    state_lock = threading.Lock()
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
        worker_runtime = main_root / ".runtime" / manifest["study_id"] / f"worker-{gpu}"
        environment.update(
            {
                "HOME": str(worker_runtime / "home"),
                "XDG_CACHE_HOME": str(worker_runtime / "cache"),
                "HF_HOME": str(worker_runtime / "cache" / "huggingface"),
                "TORCH_HOME": str(worker_runtime / "cache" / "torch"),
                "LIBERO_CONFIG_PATH": str(libero_config_root / f"worker-{gpu}"),
            }
        )
        while True:
            try:
                unit, condition, report_path = jobs.get_nowait()
            except queue.Empty:
                return
            report_path.parent.mkdir(parents=True, exist_ok=False)
            log_path = report_path.parent / "run.log"
            lock = unit["expected_lock"]
            command = [
                "/root/envs/fastwam_plus/bin/python",
                str(exec_root / "tests" / "smoke_m5_libero_ttt.py"),
                "--checkpoint",
                str(checkpoint),
                "--phase-bank-dir",
                str(phase_bank),
                "--phase-manifest",
                str(phase_manifest),
                "--runtime-config",
                str(runtime_config),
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
                str(lock["max_policy_steps"]),
                "--num-wait-steps",
                str(lock["num_wait_steps"]),
                "--query-frames",
                str(lock["num_frames"]),
                "--pre-context-frames",
                str(frozen["pre_context_frames"]),
                "--post-context-frames",
                str(frozen["post_context_frames"]),
                "--retrieval-top-k",
                str(lock["retrieval_top_k"]),
                "--validation-video-count",
                str(lock["validation_video_count"]),
                "--expected-phase",
                lock["diagnosed_phase"],
                "--wrong-phase-name",
                lock["wrong_phase_name"],
                "--wrong-phase-span-index",
                str(lock["wrong_phase_span_index"]),
                "--update-steps",
                str(lock["update_steps"]),
                "--learning-rate",
                str(lock["learning_rate"]),
                "--random-token-seed",
                str(lock["random_token_seed"]),
                "--contact-perturbation",
                lock["contact_perturbation_mode"],
                "--contact-perturbation-steps",
                str(lock["contact_perturbation_steps"]),
                "--device",
                "cuda:0",
                "--action-stats-key",
                frozen["action_stats_key"],
                "--allow-no-trigger",
                "--output",
                str(report_path),
                "--libero-python-path",
                "/root/envs/gr00t_libero/lib/python3.10/site-packages",
                "--libero-python-path",
                "/mnt/afs/zhengmingkai/raozf/benchmark/Isaac-GR00T/external_dependencies/LIBERO",
            ]
            if lock.get("wrong_phase_offset_frames") is not None:
                command.extend(["--wrong-phase-offset-frames", str(lock["wrong_phase_offset_frames"])])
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
            result = {
                "unit_id": unit["unit_id"],
                "condition": condition,
                "gpu": gpu,
                "exit_code": completed.returncode,
                "started_at_unix": started,
                "finished_at_unix": time.time(),
                "report": str(report_path),
                "log": str(log_path),
            }
            (report_path.parent / "exit_code").write_text(
                f"{completed.returncode}\n", encoding="utf-8"
            )
            with state_lock:
                state["completed_jobs"] += 1
                state["failed_jobs"] += int(completed.returncode != 0)
                state["results"].append(result)
                atomic_json(status_root / "status.json", state)
            jobs.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpu_ids]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    state["finished_at_unix"] = time.time()
    atomic_json(status_root / "status.json", state)
    raise SystemExit(1 if state["failed_jobs"] else 0)


if __name__ == "__main__":
    main()
