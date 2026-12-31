"""Run one diagnosis-gated, condition-locked MetaTTT episode in real LIBERO.

This is an engineering smoke for the complete M4 -> M3 -> M2 -> policy loop.
A single episode is not a success-rate estimate and cannot establish that one
M5 condition is better than another.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


LIBERO_DUMMY_ACTION = np.asarray([0.0] * 6 + [-1.0], dtype=np.float32)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="required except for --bank-preflight-only")
    parser.add_argument(
        "--phase-bank-dir",
        type=Path,
        help="default: legacy bank, or the manifest named by --phase-video-config",
    )
    parser.add_argument(
        "--runtime-config",
        type=Path,
        default=Path("configs/metattt_adaptation.example.yaml"),
    )
    parser.add_argument(
        "--condition",
        choices=(
            "no_ttt",
            "correct_phase",
            "full_video",
            "wrong_phase",
            "same_count_random",
            "all_data",
            "random_k",
            "oracle_k",
            "irrelevant_k",
            "mixed",
        ),
        default="correct_phase",
    )
    parser.add_argument("--stage1-registration", type=Path)
    parser.add_argument("--stage1-unit-id")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-state-id", type=int, default=0)
    parser.add_argument("--active-goal-index", type=int)
    parser.add_argument("--max-policy-steps", type=int, default=250)
    parser.add_argument("--num-wait-steps", type=int, default=10)
    parser.add_argument("--camera-size", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--query-frames", type=int)
    parser.add_argument("--pre-context-frames", type=int)
    parser.add_argument("--post-context-frames", type=int)
    parser.add_argument("--retrieval-top-k", type=int, default=3)
    parser.add_argument("--validation-video-count", type=int, default=1)
    parser.add_argument("--expected-phase", default="contact")
    parser.add_argument("--wrong-phase-name")
    parser.add_argument("--wrong-phase-span-index", type=int, default=0)
    parser.add_argument("--update-steps", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--random-token-seed", type=int, default=107)
    parser.add_argument(
        "--contact-perturbation",
        choices=(
            "none",
            "hold_closed_after_contact",
            "hold_open_after_contact",
            "hold_open_after_contact_and_stable_grasp",
        ),
        default="none",
    )
    parser.add_argument("--contact-perturbation-steps", type=int, default=0)
    parser.add_argument(
        "--visual-shift-mode",
        choices=(
            "none",
            "wrist_darken_25",
            "wrist_darken_50",
            "wrist_darken_60",
            "wrist_darken_65",
            "wrist_darken_70",
            "wrist_darken_72",
            "wrist_darken_73",
            "wrist_darken_74",
            "wrist_darken_75",
            "wrist_darken_76",
            "wrist_darken_77",
            "wrist_darken_78",
            "wrist_blackout",
        ),
        default="none",
        help="optional policy-input-only visual shift for non-Stage-1 probes",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--action-stats-key", default="franka")
    parser.add_argument("--without-state", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--capture-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-no-trigger",
        action="store_true",
        help="write a no-trigger report instead of returning a nonzero status",
    )
    parser.add_argument(
        "--trigger-eligibility-only",
        action="store_true",
        help=(
            "stop at the first accepted trigger, skip TTT, and redact task outcomes; "
            "used only to screen fresh confirmatory units before registration"
        ),
    )
    parser.add_argument(
        "--libero-python-path",
        action="append",
        type=Path,
        default=[],
        help="read-only dependency/source path appended before importing LIBERO",
    )
    parser.add_argument("--phase-manifest", type=Path)
    parser.add_argument("--phase-video-config", type=Path)
    parser.add_argument("--fixed-source-selections", type=Path,
                        help="explicit fixed-order engineering smoke, NOT dynamic retrieval")
    parser.add_argument("--held-out-selections", type=Path)
    parser.add_argument("--fixed-source-count", type=int, default=4)
    parser.add_argument("--fixed-validation-count", type=int,
                        help="default: use every video in --held-out-selections")
    parser.add_argument("--wrong-phase-offset-frames", type=int,
                        help="explicit non-overlapping temporal control, not a native phase label")
    parser.add_argument("--bank-preflight-only", action="store_true",
                        help="validate bank/config/split without model loading or rollout")
    return parser.parse_args(argv)


def _prepare_outputs(output: Path, capture_dir: Path | None) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if capture_dir is not None:
        if capture_dir.exists() and any(capture_dir.iterdir()):
            raise FileExistsError(f"capture directory must be empty: {capture_dir}")
        (capture_dir / "agentview").mkdir(parents=True, exist_ok=True)
        (capture_dir / "wrist").mkdir(parents=True, exist_ok=True)


def _append_libero_paths(paths: list[Path]) -> list[str]:
    resolved = []
    for path in paths:
        path = path.expanduser().resolve()
        if not path.is_dir():
            raise NotADirectoryError(path)
        value = str(path)
        if value not in sys.path:
            sys.path.append(value)
        resolved.append(value)
    return resolved


def _git_revision(project_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _resize_rgb(image: np.ndarray, size: int) -> np.ndarray:
    import cv2

    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def _save_inputs(
    capture_dir: Path | None,
    *,
    policy_step: int,
    agent_image: np.ndarray,
    wrist_image: np.ndarray,
) -> dict[str, str]:
    if capture_dir is None:
        return {}
    from PIL import Image

    agent_relative = Path("agentview") / f"policy_{policy_step:04d}.png"
    wrist_relative = Path("wrist") / f"policy_{policy_step:04d}.png"
    Image.fromarray(agent_image).save(capture_dir / agent_relative)
    Image.fromarray(wrist_image).save(capture_dir / wrist_relative)
    return {
        "agentview": agent_relative.as_posix(),
        "wrist": wrist_relative.as_posix(),
    }


def _seed_action(seed: int, torch: Any) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _predict_action_tensor(
    model: Any,
    *,
    agent_image: np.ndarray,
    wrist_image: np.ndarray,
    instruction: str,
    state: np.ndarray | None,
    seed: int,
    torch: Any,
) -> Any:
    from PIL import Image

    _seed_action(seed, torch)
    response = model.predict_action(
        batch_images=[[Image.fromarray(agent_image), Image.fromarray(wrist_image)]],
        instructions=[instruction],
        state=state,
    )
    actions = np.asarray(response["normalized_actions"], dtype=np.float32)
    return response, torch.from_numpy(actions.copy())


def _diagnosis_record(diagnosis: Any) -> dict[str, Any]:
    return {
        "phase_name": diagnosis.phase_name,
        "phase_distribution": diagnosis.phase_distribution.tolist(),
        "confidence": diagnosis.confidence,
        "failure_type": diagnosis.failure_type,
        "risk_score": diagnosis.risk_score,
        "should_adapt": diagnosis.should_adapt,
        "retrieval_phases": list(diagnosis.retrieval_phases),
        "evidence": list(diagnosis.evidence),
        "noop_reason": diagnosis.noop_reason,
    }


def _adaptation_record(result: Any) -> dict[str, Any]:
    return {
        "transaction": dataclasses.asdict(result.transaction),
        "baseline_phase_loss": result.baseline_phase_loss,
        "baseline_nonphase_loss": result.baseline_nonphase_loss,
        "train_mask": result.train_mask.detach().cpu().tolist(),
        "validation_phase_mask": result.validation_phase_mask.detach().cpu().tolist(),
        "validation_nonphase_mask": result.validation_nonphase_mask.detach().cpu().tolist(),
    }



def prepare_phase_bank(args: argparse.Namespace, project_root: Path):
    """CPU-only preflight shared by --bank-preflight-only and the real runner."""

    from metattt.data import PhaseSelection
    from metattt.evaluation.phase_bank_runtime import (
        load_fixed_source_split, resolve_phase_bank_runtime,
    )
    from metattt.evaluation.phase_controls import (
        TEMPORAL_OFFSET_PHASE, temporal_offset_manifest,
    )

    if (args.stage1_registration is not None) != (args.stage1_unit_id is not None):
        raise ValueError("Stage 1 registration and unit ID must be supplied together")
    if args.stage1_registration is not None and args.trigger_eligibility_only:
        raise ValueError("eligibility mode cannot use a Stage 1 registration")
    bank = resolve_phase_bank_runtime(
        project_root=project_root, bank_dir=args.phase_bank_dir,
        manifest_path=args.phase_manifest, phase_video_config=args.phase_video_config,
        num_frames=args.query_frames, pre_context_frames=args.pre_context_frames,
        post_context_frames=args.post_context_frames, camera_size=args.camera_size,
    )
    if args.stage1_registration is not None:
        registration = json.loads(args.stage1_registration.read_text(encoding="utf-8"))
        registered_manifest = Path(registration["phase_manifest_path"]).resolve(strict=True)
        if bank.manifest_path != registered_manifest:
            raise ValueError("phase manifest differs from Stage 1 registration")
        for key, actual in (("num_frames", bank.window.num_frames),
                            ("pre_context_frames", bank.window.pre_context_frames),
                            ("post_context_frames", bank.window.post_context_frames)):
            if actual != registration["runtime"][key]:
                raise ValueError(f"phase-video {key} differs from Stage 1 registration")
        if bank.decode_size != (args.camera_size, args.camera_size):
            raise ValueError("Stage 1 preprocessing must match its registered camera-size protocol")
    args.query_frames = bank.window.num_frames
    args.pre_context_frames = bank.window.pre_context_frames
    args.post_context_frames = bank.window.post_context_frames
    fixed_mode = args.fixed_source_selections is not None
    if fixed_mode != (args.held_out_selections is not None):
        raise ValueError("fixed selection requires both train and held-out selection files")
    if fixed_mode and (args.stage1_registration is not None or args.trigger_eligibility_only):
        raise ValueError("fixed-source smoke cannot replace registered Stage 1 or eligibility selection")
    if args.wrong_phase_offset_frames is not None:
        if args.stage1_registration is not None:
            raise ValueError("Stage 1 source conditions do not accept a temporal phase control")
        if args.wrong_phase_name not in {None, TEMPORAL_OFFSET_PHASE} or args.wrong_phase_span_index != 0:
            raise ValueError("temporal offset must use its reserved phase name and span 0")
        if args.expected_phase == "any":
            raise ValueError("temporal offset requires a concrete --expected-phase")
        args.wrong_phase_name = TEMPORAL_OFFSET_PHASE
    elif args.wrong_phase_name is None:
        args.wrong_phase_name = "pre_contact"
    train = validation = None
    selection_report = {"mode": "registered_stage1" if args.stage1_registration else "embedding_retrieval"}
    if fixed_mode:
        if args.condition not in {"no_ttt", "correct_phase", "full_video", "wrong_phase", "same_count_random"}:
            raise ValueError("fixed-source smoke supports only the five M5 phase-token conditions")
        def selection_path(path):
            return (path if path.is_absolute() else project_root / path).resolve(strict=True)
        train_path = selection_path(args.fixed_source_selections)
        heldout_path = selection_path(args.held_out_selections)
        train, validation = load_fixed_source_split(
            bank.manifest, train_path, heldout_path,
            train_count=args.fixed_source_count, validation_count=args.fixed_validation_count,
        )
        if args.expected_phase != "any" and any(s.phase_name != args.expected_phase for s in train + validation):
            raise ValueError("fixed selections must match --expected-phase")
        selection_report = {
            "mode": "fixed_order_engineering_smoke", "dynamic_retrieval_performed": False,
            "train_selection_path": str(train_path), "train_selection_sha256": _sha256_file(train_path),
            "held_out_selection_path": str(heldout_path), "held_out_selection_sha256": _sha256_file(heldout_path),
            "train_video_ids": [s.video_id for s in train],
            "held_out_video_ids": [s.video_id for s in validation],
        }
    needs_embeddings = not fixed_mode and args.stage1_registration is None and not args.trigger_eligibility_only
    embedding_path = bank.manifest_path.parent / "phase_embeddings.pt"
    if needs_embeddings and not embedding_path.is_file():
        raise FileNotFoundError(
            f"missing phase embedding cache: {embedding_path}; build real embeddings for retrieval, "
            "or explicitly use --fixed-source-selections AND --held-out-selections for an engineering smoke"
        )
    control_selections = train if train is not None else tuple(
        PhaseSelection(v.video_id, args.expected_phase, i)
        for v in bank.manifest for i, _ in enumerate(v.spans_for(args.expected_phase))
    )
    if args.wrong_phase_offset_frames is not None:
        if not control_selections:
            raise ValueError("no source spans for the temporal control")
        temporal_offset_manifest(
            bank.manifest, control_selections, offset_frames=args.wrong_phase_offset_frames,
            window_config=bank.window,
        )
    elif args.condition == "wrong_phase":
        selected_ids = {s.video_id for s in control_selections}
        for video in bank.manifest:
            if (
                video.video_id in selected_ids
                and len(video.spans_for(args.wrong_phase_name)) <= args.wrong_phase_span_index
            ):
                raise ValueError(
                    f"{video.video_id}: no native phase {args.wrong_phase_name!r}; "
                    "supply an explicit --wrong-phase-offset-frames control instead"
                )
    return bank, train, validation, selection_report

def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    bank_runtime, fixed_train, fixed_validation, source_selection_report = prepare_phase_bank(args, project_root)
    fixed_mode = fixed_train is not None
    if args.bank_preflight_only:
        _prepare_outputs(args.output, None)
        args.output.write_text(json.dumps({
            "bank_preflight_passed": True, "model_loaded": False, "rollout_executed": False,
            "media_decoded": False, "manifest_sha256": _sha256_file(bank_runtime.manifest_path),
            "phase_bank": bank_runtime.as_report_dict(), "source_selection": source_selection_report,
            "wrong_phase_name": args.wrong_phase_name,
            "wrong_phase_offset_frames": args.wrong_phase_offset_frames,
        }, indent=2) + "\n", encoding="utf-8")
        return
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required for a real rollout")
    checkpoint_path = args.checkpoint.expanduser().absolute()
    checkpoint_realpath = checkpoint_path.resolve(strict=True)
    phase_bank_dir = bank_runtime.manifest_path.parent
    runtime_config_path = (
        args.runtime_config
        if args.runtime_config.is_absolute()
        else project_root / args.runtime_config
    ).resolve()
    stage1_mode = args.stage1_registration is not None
    eligibility_mode = args.trigger_eligibility_only
    if stage1_mode != (args.stage1_unit_id is not None):
        raise ValueError("Stage 1 registration and unit ID must be supplied together")
    if eligibility_mode and stage1_mode:
        raise ValueError("trigger eligibility screening cannot use a Stage 1 registration")
    if eligibility_mode and args.condition != "no_ttt":
        raise ValueError("trigger eligibility screening must use no_ttt")
    if eligibility_mode and not args.allow_no_trigger:
        raise ValueError("trigger eligibility screening must preserve no-trigger reports")
    if args.max_policy_steps <= 0 or args.num_wait_steps < 0:
        raise ValueError("invalid policy or wait-step budget")
    if args.query_frames <= 0 or args.query_frames % 2:
        raise ValueError("--query-frames must be a positive multiple of the V-JEPA2 tubelet size")
    if (
        not stage1_mode
        and not eligibility_mode
        and not fixed_mode
        and args.retrieval_top_k <= args.validation_video_count
    ):
        raise ValueError("retrieval must leave at least one training video")
    if args.expected_phase != "any" and args.expected_phase == args.wrong_phase_name:
        raise ValueError("wrong phase must differ from the expected diagnosed phase")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    manifest_path = bank_runtime.manifest_path
    phase_bank_dir = manifest_path.parent
    embedding_path = phase_bank_dir / "phase_embeddings.pt"
    if not runtime_config_path.is_file():
        raise FileNotFoundError(runtime_config_path)
    _prepare_outputs(args.output, args.capture_dir)
    dependency_paths = _append_libero_paths(args.libero_python_path)

    libero_config_root = os.environ.get("LIBERO_CONFIG_PATH")
    if not libero_config_root:
        raise RuntimeError(
            "LIBERO_CONFIG_PATH must name a prepared, worker-scoped runtime directory"
        )
    from metattt.evaluation.libero_config import prepare_libero_config

    prepare_libero_config(
        dependency_roots=[Path(path) for path in dependency_paths],
        config_root=Path(libero_config_root),
        dataset_root=Path(
            os.environ.get(
                "LIBERO_DATASET_PATH",
                str(Path(libero_config_root).parent / "libero_datasets"),
            )
        ),
    )

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    from omegaconf import OmegaConf

    from metattt.adaptation import (
        adapt_vla_jepa_condition_batches,
        build_vla_jepa_ttt_runtime,
    )
    from metattt.data import build_phase_bank_decoder
    from metattt.diagnostics import (
        LiberoOracleAdapter,
        OraclePhaseMonitor,
        SimulatorOracleAdapterConfig,
        resolve_libero_interaction_target,
        resolve_libero_target_object,
    )
    from metattt.evaluation import (
        LiberoActionChunkBuffer,
        LiberoContactActionPerturbation,
        M5Condition,
        encode_m5_query_video,
        libero_policy_state,
        libero_step_signals,
        prepare_m5_condition_from_diagnosis,
        rotate_libero_image,
    )
    from metattt.evaluation.stage1_registration import (
        stage1_plan_from_mapping,
        validate_stage1_registration,
    )
    from metattt.evaluation.stage1_selection import (
        STAGE1_SELECTION_CONDITIONS,
        Stage1SelectionCondition,
    )
    from metattt.evaluation.stage1_shifts import (
        apply_stage1_visual_shift,
        shift_by_id,
    )
    from metattt.evaluation.stage1_source_bridge import build_stage1_condition_batches
    from metattt.memory import (
        PhaseEmbeddingIndex,
        PhaseRetrievalConfig,
        VJEPA2PhaseEncoder,
        load_phase_embedding_cache,
    )
    from starVLA.model.framework.base_framework import baseframework

    _seed_action(args.seed, torch)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("the real MetaTTT smoke requires an available C500 device")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    load_started = time.perf_counter()
    model = baseframework.from_pretrained(str(checkpoint_path))
    if not args.no_bf16:
        model = model.to(torch.bfloat16)
    model = model.to(device).eval()
    model.requires_grad_(False)
    model_load_seconds = time.perf_counter() - load_started

    try:
        action_statistics = model.norm_stats[args.action_stats_key]["action"]
    except KeyError as exc:
        raise KeyError(f"checkpoint lacks action statistics {args.action_stats_key!r}") from exc
    chunk_size = int(model.future_action_window_size) + 1
    action_buffer = LiberoActionChunkBuffer(
        chunk_size=chunk_size,
        action_statistics=action_statistics,
    )
    contact_perturbation = LiberoContactActionPerturbation(
        mode=args.contact_perturbation,
        steps=args.contact_perturbation_steps,
    )

    stage1_registration = None
    stage1_unit = None
    stage1_plan = None
    stage1_shift = None
    visual_shift_mode = args.visual_shift_mode
    if stage1_mode:
        assert args.stage1_registration is not None and args.stage1_unit_id is not None
        registration_path = args.stage1_registration.resolve(strict=True)
        stage1_registration = json.loads(registration_path.read_text(encoding="utf-8"))
        registration_violations = validate_stage1_registration(stage1_registration)
        if registration_violations:
            raise ValueError(
                "invalid Stage 1 registration: " + "; ".join(registration_violations)
            )
        if args.condition not in STAGE1_SELECTION_CONDITIONS:
            raise ValueError("Stage 1 mode requires one of the six source conditions")
        if args.action_stats_key != stage1_registration["runtime"]["action_stats_key"]:
            raise ValueError("Stage 1 action statistics key differs from registration")
        matches = [
            row
            for row in stage1_registration["units"]
            if row["unit_id"] == args.stage1_unit_id
        ]
        if len(matches) != 1:
            raise KeyError(f"unknown Stage 1 unit {args.stage1_unit_id!r}")
        stage1_unit = matches[0]
        if (
            args.suite != stage1_unit["suite"]
            or args.task_id != stage1_unit["task_id"]
            or args.init_state_id != stage1_unit["init_state_id"]
            or args.seed != stage1_unit["action_seed"]
        ):
            raise ValueError("Stage 1 CLI environment identity differs from registration")
        stage1_plan = stage1_plan_from_mapping(
            stage1_registration["plans"][stage1_unit["shift_id"]]
        )
        shift_catalog_path = Path(stage1_registration["shift_catalog_path"]).resolve(
            strict=True
        )
        shift_catalog = json.loads(shift_catalog_path.read_text(encoding="utf-8"))
        stage1_shift = shift_by_id(shift_catalog, stage1_unit["shift_id"])
        visual_shift_mode = stage1_shift["visual_shift"]["mode"]
        expected_action = stage1_shift["contact_action_perturbation"]
        if (
            args.contact_perturbation != expected_action["mode"]
            or args.contact_perturbation_steps != expected_action["steps"]
            or args.expected_phase != stage1_shift["expected_phase"]
        ):
            raise ValueError("Stage 1 CLI shift settings differ from registration")

    manifest = bank_runtime.manifest
    embedding_entries = (
        []
        if stage1_mode or eligibility_mode or fixed_mode
        else load_phase_embedding_cache(embedding_path)
    )
    index = (
        None
        if stage1_mode or eligibility_mode or fixed_mode
        else PhaseEmbeddingIndex(manifest, embedding_entries)
    )
    annotation_hashes = {
        video.metadata.get("annotations_sha256")
        for video in manifest
        if video.metadata.get("annotations_sha256") is not None
    }
    if len(annotation_hashes) > 1:
        raise ValueError("phase bank mixes multiple annotation attestations")
    annotation_attestation_sha256 = (
        next(iter(annotation_hashes)) if annotation_hashes else None
    )
    adaptation_view_protocol = bank_runtime.as_report_dict()["adaptation_view_protocol"]
    phase_bank_decoder = build_phase_bank_decoder(
        manifest, output_size=bank_runtime.decode_size, video_root=bank_runtime.video_root,
    )
    query_encoder = VJEPA2PhaseEncoder(model.vj_encoder, model.vj_processor)
    tubelet_size = query_encoder.tubelet_size
    bank_runtime.build_collator(tubelet_size)  # fail before rollout on a checkpoint mismatch
    if args.query_frames % tubelet_size:
        raise ValueError("query frame count is not divisible by the checkpoint tubelet size")

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    initial_states = suite.get_task_init_states(args.task_id)
    if not 0 <= args.init_state_id < len(initial_states):
        raise IndexError("--init-state-id is out of range")
    bddl_path = suite.get_task_bddl_file_path(args.task_id)
    problem_info = robosuite_parse_problem(bddl_path)
    environment = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=args.camera_size,
        camera_widths=args.camera_size,
        ignore_done=True,
    )

    episode_id = (
        f"m5-{args.condition}-{args.suite}-{args.task_id}-init-{args.init_state_id}"
    )
    trace: list[dict[str, Any]] = []
    adaptation_candidates: list[dict[str, Any]] = []
    prepared_report = None
    adaptation_report = None
    trainable_parameter_count = 0
    action_chunk_discarded = False
    adaptation_attempted = False
    trigger_policy_step = None
    success_seen = False
    inference_seconds: list[float] = []
    final_signals = None
    target_resolution = None
    interaction_target = None
    runtime = None
    rollout_started = time.perf_counter()
    try:
        environment.seed(args.seed)
        environment.reset()
        observation = environment.set_init_state(initial_states[args.init_state_id])
        target_resolution = resolve_libero_target_object(
            problem_info,
            active_goal_index=args.active_goal_index,
            observation_keys=observation,
        )
        interaction_target = resolve_libero_interaction_target(environment, target_resolution)
        adapter = LiberoOracleAdapter(
            SimulatorOracleAdapterConfig(
                target_object=target_resolution.target_object,
                object_label=target_resolution.object_label,
                action_semantics=(
                    target_resolution.goal_predicate[0]
                    if target_resolution.goal_predicate is not None
                    else "contact",
                ),
                target_geometry_names=interaction_target.contact_geometries,
                target_position_geometry_name=interaction_target.position_geometry_name,
            )
        )

        simulator_step = 0
        for _ in range(args.num_wait_steps):
            observation, reward, done, info = environment.step(LIBERO_DUMMY_ACTION)
            signals = libero_step_signals(environment, reward=reward, done=done)
            reduced = adapter.observe(
                environment,
                observation,
                episode_id=episode_id,
                step_index=simulator_step,
                action=LIBERO_DUMMY_ACTION,
                info=info,
            )
            trace.append(
                {
                    "kind": "settle",
                    "simulator_step": simulator_step,
                    "policy_step": None,
                    "reward": signals.reward,
                    "done": signals.done,
                    "task_predicate": signals.task_predicate,
                    "target_contact": reduced.target_contact,
                    "stable_grasp": reduced.stable_grasp,
                }
            )
            final_signals = signals
            success_seen = success_seen or signals.success
            simulator_step += 1

        adapter.reset_episode(episode_id)
        monitor = OraclePhaseMonitor(episode_id=episode_id, instruction=task.language)
        recent_agent_frames: deque[np.ndarray] = deque(maxlen=args.query_frames)
        recent_agent_frames.append(rotate_libero_image(observation["agentview_image"]))

        for policy_step in range(args.max_policy_steps):
            agent_image = _resize_rgb(
                rotate_libero_image(observation["agentview_image"]), args.image_size
            )
            wrist_image = _resize_rgb(
                rotate_libero_image(observation["robot0_eye_in_hand_image"]),
                args.image_size,
            )
            visual_shift = apply_stage1_visual_shift(
                agent_image,
                wrist_image,
                mode=visual_shift_mode,
            )
            policy_agent_image = visual_shift.agent_image
            policy_wrist_image = visual_shift.wrist_image
            input_files = _save_inputs(
                args.capture_dir,
                policy_step=policy_step,
                agent_image=policy_agent_image,
                wrist_image=policy_wrist_image,
            )
            state = None
            if not args.without_state:
                state = libero_policy_state(observation)[None, None, :]

            normalized_chunk = None
            inference_time = None
            inference_seed = None
            if action_buffer.needs_inference:
                inference_seed = args.seed + 1000 * policy_step
                inference_started = time.perf_counter()
                response, _ = _predict_action_tensor(
                    model,
                    agent_image=policy_agent_image,
                    wrist_image=policy_wrist_image,
                    instruction=str(task.language),
                    state=state,
                    seed=inference_seed,
                    torch=torch,
                )
                inference_time = time.perf_counter() - inference_started
                inference_seconds.append(inference_time)
                normalized_actions = np.asarray(response["normalized_actions"])
                if normalized_actions.shape != (1, chunk_size, 7):
                    raise AssertionError(
                        f"unexpected normalized action shape {normalized_actions.shape}"
                    )
                normalized_chunk = normalized_actions[0]

            policy_action = action_buffer.consume(normalized_chunk)
            perturbation_application = contact_perturbation.apply(
                policy_step,
                policy_action.simulator,
            )
            executed_action = perturbation_application.action
            observation, reward, done, info = environment.step(executed_action)
            recent_agent_frames.append(
                rotate_libero_image(observation["agentview_image"])
            )
            signals = libero_step_signals(environment, reward=reward, done=done)
            reduced = adapter.observe(
                environment,
                observation,
                episode_id=episode_id,
                step_index=policy_step,
                action=executed_action,
                info=info,
            )
            diagnosis = monitor.update(reduced)
            contact_perturbation.observe(
                policy_step,
                target_contact=reduced.target_contact,
                stable_grasp=reduced.stable_grasp,
            )
            record = {
                "kind": "policy",
                "simulator_step": simulator_step,
                "policy_step": policy_step,
                "reward": signals.reward,
                "done": signals.done,
                "task_predicate": signals.task_predicate,
                "target_contact": reduced.target_contact,
                "stable_grasp": reduced.stable_grasp,
                "object_speed": reduced.object_speed,
                "eef_object_distance": reduced.eef_object_distance,
                "phase": diagnosis.phase_name,
                "phase_confidence": diagnosis.confidence,
                "should_adapt": diagnosis.should_adapt,
                "failure_type": diagnosis.failure_type,
                "chunk_offset": policy_action.chunk_offset,
                "inference_step": policy_action.inference_step,
                "inference_seed": inference_seed,
                "inference_seconds": inference_time,
                "normalized_action": policy_action.normalized.astype(float).tolist(),
                "unnormalized_action": policy_action.unnormalized.astype(float).tolist(),
                "policy_simulator_action": policy_action.simulator.astype(float).tolist(),
                "simulator_action": executed_action.astype(float).tolist(),
                "contact_perturbation": {
                    "applied": perturbation_application.applied,
                    "source_contact_policy_step": (
                        perturbation_application.source_contact_policy_step
                    ),
                    "application_index": perturbation_application.application_index,
                },
                "input_images": input_files,
                "visual_shift": visual_shift.report(),
            }

            if diagnosis.should_adapt and not adaptation_attempted:
                candidate = _diagnosis_record(diagnosis)
                candidate["policy_step"] = policy_step
                candidate["history_frames"] = len(recent_agent_frames)
                expected = args.expected_phase == "any" or diagnosis.phase_name == args.expected_phase
                candidate["accepted_by_experiment"] = expected
                adaptation_candidates.append(candidate)
                if expected:
                    if len(recent_agent_frames) != args.query_frames:
                        raise RuntimeError("accepted diagnosis occurred before query history was full")
                    adaptation_attempted = True
                    trigger_policy_step = policy_step
                    if eligibility_mode:
                        record["eligibility_event"] = {
                            "accepted": True,
                            "phase": diagnosis.phase_name,
                            "policy_step": policy_step,
                            "ttt_executed": False,
                        }
                        trace.append(record)
                        final_signals = signals
                        success_seen = success_seen or signals.success
                        simulator_step += 1
                        print(
                            json.dumps(
                                {
                                    "policy_step": policy_step,
                                    "phase": diagnosis.phase_name,
                                    "triggered": True,
                                    "outcome_redacted": True,
                                },
                                sort_keys=True,
                            ),
                            flush=True,
                        )
                        break
                    window_config = bank_runtime.window
                    collator = bank_runtime.build_collator(tubelet_size)
                    if stage1_mode:
                        assert stage1_plan is not None
                        prepared = build_stage1_condition_batches(
                            manifest,
                            stage1_plan,
                            Stage1SelectionCondition(args.condition),
                            phase_name=diagnosis.phase_name,
                            decoder=phase_bank_decoder,
                            window_config=window_config,
                            collator=collator,
                        )
                        prepared_report = prepared.as_report_dict()
                        prepared_report.update(
                            {
                                "plan_sha256": stage1_plan.plan_sha256,
                                "pool_manifest_sha256": stage1_plan.pool_manifest_sha256,
                                "shift_id": stage1_plan.shift_id,
                                "diagnosed_phase": diagnosis.phase_name,
                                "token_rule": "correct_diagnosed_phase_for_every_source_condition",
                            }
                        )
                        train_batch = prepared.train_batch
                        validation_batch = prepared.validation_batch
                        prepared_adapts = prepared.source.adapts
                        prepared_lock_id = stage1_plan.plan_sha256
                    elif fixed_mode:
                        from metattt.evaluation.m5_pipeline import prepare_m5_condition_from_fixed_selections

                        prepared = prepare_m5_condition_from_fixed_selections(
                            diagnosis, condition=M5Condition(args.condition), manifest=manifest,
                            train_selections=fixed_train, validation_selections=fixed_validation,
                            decoder=phase_bank_decoder, window_config=window_config, collator=collator,
                            checkpoint_id=f"{checkpoint_realpath}:{checkpoint_realpath.stat().st_size}",
                            suite=args.suite, task_id=args.task_id, init_state_id=args.init_state_id,
                            action_seed=args.seed, max_policy_steps=args.max_policy_steps,
                            num_wait_steps=args.num_wait_steps, action_chunk_size=chunk_size,
                            trigger_policy_step=policy_step, wrong_phase_name=args.wrong_phase_name,
                            wrong_phase_span_index=args.wrong_phase_span_index,
                            wrong_phase_offset_frames=args.wrong_phase_offset_frames,
                            update_steps=args.update_steps, learning_rate=args.learning_rate,
                            random_token_seed=args.random_token_seed,
                            contact_perturbation_mode=args.contact_perturbation,
                            contact_perturbation_steps=args.contact_perturbation_steps,
                        )
                        prepared_report = prepared.as_report_dict()
                        train_batch = prepared.batches.train_batch
                        validation_batch = prepared.batches.validation_batch
                        prepared_adapts = M5Condition(args.condition) is not M5Condition.NO_TTT
                        prepared_lock_id = prepared.lock.lock_id
                    else:
                        query_video = torch.from_numpy(
                            np.stack(tuple(recent_agent_frames))
                        ).permute(0, 3, 1, 2).unsqueeze(0).contiguous()
                        with torch.autocast(
                            "cuda", dtype=torch.bfloat16, enabled=not args.no_bf16
                        ):
                            query_embedding = encode_m5_query_video(
                                query_video,
                                phase_name=diagnosis.phase_name,
                                instruction=str(task.language),
                                encoder=query_encoder,
                            )
                        assert index is not None
                        prepared = prepare_m5_condition_from_diagnosis(
                            diagnosis,
                            condition=M5Condition(args.condition),
                            query_visual_embedding=query_embedding,
                            index=index,
                            retrieval_config=PhaseRetrievalConfig(
                                top_k=args.retrieval_top_k,
                                diversity_fields=(),
                            ),
                            decoder=phase_bank_decoder,
                            window_config=window_config,
                            collator=collator,
                            checkpoint_id=f"{checkpoint_realpath}:{checkpoint_realpath.stat().st_size}",
                            suite=args.suite,
                            task_id=args.task_id,
                            init_state_id=args.init_state_id,
                            action_seed=args.seed,
                            max_policy_steps=args.max_policy_steps,
                            num_wait_steps=args.num_wait_steps,
                            action_chunk_size=chunk_size,
                            trigger_policy_step=policy_step,
                            wrong_phase_name=args.wrong_phase_name,
                            wrong_phase_span_index=args.wrong_phase_span_index,
                            update_steps=args.update_steps,
                            learning_rate=args.learning_rate,
                            random_token_seed=args.random_token_seed,
                            contact_perturbation_mode=args.contact_perturbation,
                            contact_perturbation_steps=args.contact_perturbation_steps,
                            validation_video_count=args.validation_video_count,
                            wrong_phase_offset_frames=args.wrong_phase_offset_frames,
                            domain_labels=("libero", "simulator"),
                        )
                        prepared_report = prepared.as_report_dict()
                        prepared_report["query"]["recent_policy_steps"] = list(
                            range(policy_step - args.query_frames + 1, policy_step + 1)
                        )
                        train_batch = prepared.batches.train_batch
                        validation_batch = prepared.batches.validation_batch
                        prepared_adapts = M5Condition(args.condition) is not M5Condition.NO_TTT
                        prepared_lock_id = prepared.lock.lock_id

                    if prepared_adapts:
                        if train_batch is None or validation_batch is None:
                            raise AssertionError("adapting condition produced no train/validation batch")
                        runtime_config = OmegaConf.load(runtime_config_path)
                        runtime_config.metattt.adaptation.max_steps = args.update_steps
                        runtime_config.metattt.adaptation.learning_rate = args.learning_rate
                        runtime = build_vla_jepa_ttt_runtime(model, runtime_config)
                        trainable_parameter_count = sum(
                            parameter.numel()
                            for parameter in runtime.adapters.adapter_parameters()
                        )
                        validation_agent = _resize_rgb(
                            rotate_libero_image(observation["agentview_image"]),
                            args.image_size,
                        )
                        validation_wrist = _resize_rgb(
                            rotate_libero_image(observation["robot0_eye_in_hand_image"]),
                            args.image_size,
                        )
                        validation_shift = apply_stage1_visual_shift(
                            validation_agent,
                            validation_wrist,
                            mode=visual_shift_mode,
                        )
                        validation_state = None
                        if not args.without_state:
                            validation_state = libero_policy_state(observation)[None, None, :]

                        def action_closure():
                            _, tensor = _predict_action_tensor(
                                model,
                                agent_image=validation_shift.agent_image,
                                wrist_image=validation_shift.wrist_image,
                                instruction=str(task.language),
                                state=validation_state,
                                seed=args.random_token_seed + 1_000_000,
                                torch=torch,
                            )
                            return tensor

                        adaptation_started = time.perf_counter()
                        adaptation = adapt_vla_jepa_condition_batches(
                            runtime,
                            model,
                            train_batch,
                            validation_batch,
                            episode_id=episode_id,
                            action_closure=action_closure,
                        )
                        adaptation_report = _adaptation_record(adaptation)
                        adaptation_report["seconds"] = time.perf_counter() - adaptation_started
                        if adaptation.transaction.committed:
                            action_buffer.discard_pending_chunk()
                            action_chunk_discarded = True
                        record["adaptation_event"] = {
                            "condition": args.condition,
                            "lock_id": prepared_lock_id,
                            "committed": adaptation.transaction.committed,
                            "rolled_back": adaptation.transaction.rolled_back,
                            "old_action_chunk_discarded": action_chunk_discarded,
                        }
                    else:
                        record["adaptation_event"] = {
                            "condition": args.condition,
                            "lock_id": prepared_lock_id,
                            "committed": False,
                            "rolled_back": False,
                            "old_action_chunk_discarded": False,
                        }

            trace.append(record)
            final_signals = signals
            success_seen = success_seen or signals.success
            simulator_step += 1
            if policy_action.inference_step or diagnosis.should_adapt or signals.success:
                progress = {
                    "policy_step": policy_step,
                    "phase": diagnosis.phase_name,
                    "should_adapt": diagnosis.should_adapt,
                    "condition": args.condition,
                }
                if not eligibility_mode:
                    progress["task_predicate"] = signals.task_predicate
                print(json.dumps(progress, sort_keys=True), flush=True)
            if signals.success:
                break
    finally:
        environment.close()

    if final_signals is None or target_resolution is None or interaction_target is None:
        raise AssertionError("rollout produced no simulator evidence")
    policy_records = [record for record in trace if record["kind"] == "policy"]
    report_trace = trace
    if eligibility_mode:
        outcome_fields = {"reward", "done", "task_predicate"}
        report_trace = [
            {key: value for key, value in record.items() if key not in outcome_fields}
            for record in trace
        ]
    report = {
        "schema_version": 1,
        "run_kind": (
            "real_libero_trigger_eligibility_screen"
            if eligibility_mode
            else (
                "real_libero_stage1_source_selection"
                if stage1_mode
                else "real_libero_condition_locked_metattt_smoke"
            )
        ),
        "claim_boundary": (
            "One real-checkpoint, real-LIBERO engineering episode. It verifies plumbing only; "
            "it is not a success-rate estimate or evidence of a MetaTTT condition advantage."
        ),
        "project_revision": _git_revision(project_root),
        "condition": args.condition,
        "stage1_registration": (
            None
            if not stage1_mode
            else {
                "path": str(args.stage1_registration.resolve(strict=True)),
                "study_id": stage1_registration["study_id"],
                "registration_sha256": stage1_registration["registration_sha256"],
                "unit_id": stage1_unit["unit_id"],
                "shift_id": stage1_unit["shift_id"],
                "plan_sha256": stage1_plan.plan_sha256,
                "pool_manifest_sha256": stage1_plan.pool_manifest_sha256,
                "shift": stage1_shift,
            }
        ),
        "checkpoint": {
            "path": str(checkpoint_path),
            "realpath": str(checkpoint_realpath),
            "bytes": checkpoint_realpath.stat().st_size,
            "action_stats_key": args.action_stats_key,
            "dtype": "float32" if args.no_bf16 else "bfloat16",
            "device": str(device),
        },
        "environment": {
            "suite": args.suite,
            "task_id": args.task_id,
            "init_state_id": args.init_state_id,
            "seed": args.seed,
            "instruction": task.language,
            "bddl_path": str(bddl_path),
            "target_object": target_resolution.target_object,
            "object_label": target_resolution.object_label,
            "target_position_geometry": interaction_target.position_geometry_name,
            "dependency_paths": dependency_paths,
        },
        "phase_bank": {
            "directory": str(phase_bank_dir),
            "manifest_sha256": _sha256_file(manifest_path),
            "embeddings_sha256": (
                None
                if stage1_mode or eligibility_mode or fixed_mode
                else _sha256_file(embedding_path)
            ),
            "annotation_attestation_sha256": annotation_attestation_sha256,
            "video_count": len(manifest),
            "embedding_count": (
                None if stage1_mode or eligibility_mode or fixed_mode else len(embedding_entries)
            ),
            "embedding_dimension": (
                None if stage1_mode or eligibility_mode or fixed_mode else index.visual_dimension
            ),
            "query_frames": args.query_frames,
            **bank_runtime.as_report_dict(),
            "source_selection": source_selection_report,
            "adaptation_view_protocol": adaptation_view_protocol,
        },
        "trigger": {
            "required_expected_phase": args.expected_phase,
            "triggered": adaptation_attempted,
            "policy_step": trigger_policy_step,
            "candidates": adaptation_candidates,
        },
        "condition_plan": prepared_report,
        "adaptation": adaptation_report,
        "runtime": {
            "update_steps": args.update_steps,
            "learning_rate": args.learning_rate,
            "trainable_parameter_count": trainable_parameter_count,
            "action_chunk_discarded_after_commit": action_chunk_discarded,
            "contact_perturbation": contact_perturbation.as_report_dict(),
            "visual_shift_mode": visual_shift_mode,
        },
        "outcome": (
            {
                "redacted_for_outcome_blind_screening": True,
                "success": None,
                "canonical_signal": None,
                "final_task_predicate": None,
                "final_reward": None,
                "final_done": None,
                "settle_steps": args.num_wait_steps,
                "policy_steps": len(policy_records),
                "inference_calls": len(inference_seconds),
            }
            if eligibility_mode
            else {
                "success": success_seen,
                "canonical_signal": "task_predicate",
                "final_task_predicate": final_signals.task_predicate,
                "final_reward": final_signals.reward,
                "final_done": final_signals.done,
                "settle_steps": args.num_wait_steps,
                "policy_steps": len(policy_records),
                "inference_calls": len(inference_seconds),
            }
        ),
        "timing": {
            "model_load_seconds": model_load_seconds,
            "rollout_and_adaptation_seconds": time.perf_counter() - rollout_started,
            "inference_seconds": inference_seconds,
        },
        "peak_device_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "limitations": (
            [
                "Stage 1 source roles come only from the independently reviewed, registration-bound pool; this runner does not validate relevance online.",
                "A single report is not a success-rate estimate; every registered six-condition unit is required before Stage 1 evaluation.",
                "The registered shift catalog and unit set define the scope of any conclusion.",
            ]
            if stage1_mode
            else [
                "This engineering smoke does not establish independent annotation quality or policy improvement.",
                f"Source selection protocol: {source_selection_report['mode']}; "
                "fixed-order selection is not dynamic retrieval.",
                "Temporal-offset controls are derived windows, not native phase annotations.",
                "Paired multi-seed condition runs are still required for scientific conclusions.",
            ]
        ),
        "trace": report_trace,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            (
                {
                    "triggered": adaptation_attempted,
                    "trigger_policy_step": trigger_policy_step,
                    "outcome_redacted": True,
                }
                if eligibility_mode
                else report["outcome"]
            ),
            sort_keys=True,
        ),
        flush=True,
    )
    if not adaptation_attempted and not args.allow_no_trigger:
        raise RuntimeError(
            f"no accepted {args.expected_phase!r} diagnosis occurred in the episode"
        )


if __name__ == "__main__":
    main()
