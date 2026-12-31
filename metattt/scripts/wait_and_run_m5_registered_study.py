from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--exec-root", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, required=True)
    parser.add_argument("--expected-registration-file-sha256", required=True)
    parser.add_argument("--expected-study-registration-sha256", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpu-ids")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--memory-threshold-mib", type=int, default=10000)
    parser.add_argument("--utilization-threshold", type=int, default=20)
    return parser.parse_args()


def gpu_state() -> tuple[list[int], list[int]]:
    output = subprocess.check_output(["mx-smi"], text=True, stderr=subprocess.STDOUT)
    memory = [int(used) for used, _ in re.findall(r"(\d+)/(\d+)\s+MiB", output)]
    utilization = [
        int(value)
        for value in re.findall(r"\|\s*\d+\s+MetaX C500.*?\|\s*(\d+)%", output)
    ]
    if len(memory) != 8 or len(utilization) != 8:
        raise RuntimeError(
            f"expected 8 GPU rows, got memory={memory}, utilization={utilization}"
        )
    return memory, utilization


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
    gpu_ids = selected_gpu_ids(args.workers, args.gpu_ids)
    main_root = args.main_root.resolve(strict=True)
    exec_root = args.exec_root.resolve(strict=True)
    registration = args.registration.resolve(strict=True)
    launcher = args.launcher.resolve(strict=True)
    manifest = json.loads(registration.read_text(encoding="utf-8"))
    output_root = (main_root / manifest["runtime_output_root"]).resolve()
    status_root = (main_root / manifest["runtime_status_root"]).resolve()
    for runtime_path in (output_root, status_root):
        if main_root not in runtime_path.parents:
            raise RuntimeError(f"runtime path escapes project root: {runtime_path}")
    consecutive_ready = 0
    while True:
        if output_root.exists() or status_root.exists():
            raise RuntimeError("study output/status appeared while waiting; refusing duplicate start")
        try:
            memory, utilization = gpu_state()
        except Exception as error:  # waiting must fail visibly without launching
            consecutive_ready = 0
            print(f"{datetime.now().isoformat()} gpu_check_error={error!r}", flush=True)
        else:
            ready = all(
                memory[gpu] <= args.memory_threshold_mib
                and utilization[gpu] <= args.utilization_threshold
                for gpu in gpu_ids
            )
            consecutive_ready = consecutive_ready + 1 if ready else 0
            print(
                f"{datetime.now().isoformat()} memory_mib={memory} utilization={utilization} "
                f"selected_gpu_ids={list(gpu_ids)} ready={ready} "
                f"consecutive_ready={consecutive_ready}",
                flush=True,
            )
            if consecutive_ready >= 2:
                break
        time.sleep(args.poll_seconds)

    command = [
        "/mnt/afs/liwenhao/agent/<USER>/envs/lda/bin/python",
        str(launcher),
        "--main-root",
        str(main_root),
        "--exec-root",
        str(exec_root),
        "--registration",
        str(registration),
        "--expected-registration-file-sha256",
        args.expected_registration_file_sha256,
        "--expected-study-registration-sha256",
        args.expected_study_registration_sha256,
        "--workers",
        str(args.workers),
        "--gpu-ids",
        ",".join(str(gpu) for gpu in gpu_ids),
    ]
    print(f"{datetime.now().isoformat()} launching_registered_study_once", flush=True)
    completed = subprocess.run(command, check=False)
    print(
        f"{datetime.now().isoformat()} registered_study_exit={completed.returncode}",
        flush=True,
    )
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
