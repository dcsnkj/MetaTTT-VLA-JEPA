"""Condition-locked data plans for the M5 MetaTTT experiment.

The five conditions share the same environment seed, checkpoint, diagnosed
phase, retrieved videos, held-out-video split, update budget, and action
observation.  Only the permitted learning-token rule changes.  This module is
deliberately independent of LIBERO so the scientific contract can be tested on
CPU before a real checkpoint is loaded.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

import torch
from torch import Tensor

from metattt.data.phase_video_dataset import (
    PhaseSelection,
    PhaseVideoCollator,
    PhaseVideoDataset,
    VideoDecoder,
)
from metattt.data.phase_window import PhaseWindowConfig
from metattt.memory import PhaseManifest, RetrievedPhaseSpan
from metattt.schemas import PhaseTokenBatch, RetrievedPhaseExperience


class M5Condition(str, Enum):
    NO_TTT = "no_ttt"
    CORRECT_PHASE = "correct_phase"
    FULL_VIDEO = "full_video"
    WRONG_PHASE = "wrong_phase"
    SAME_COUNT_RANDOM = "same_count_random"


TokenBudgetProtocol = Literal[
    "none",
    "phase_selected_reference",
    "fixed_video_explicit",
    "matched_phase_token_mass",
]

ContactPerturbationLockMode = Literal[
    "none",
    "hold_closed_after_contact",
    "hold_open_after_contact",
    "hold_open_after_contact_and_stable_grasp",
]


@dataclass(frozen=True, slots=True)
class M5ConditionSpec:
    condition: M5Condition
    adapts: bool
    sampling_scope: Literal["none", "phase_window", "full_video"]
    mask_rule: Literal[
        "none", "correct_phase", "all_future", "wrong_phase", "random"
    ]
    token_budget_protocol: TokenBudgetProtocol


M5_CONDITION_SPECS = {
    M5Condition.NO_TTT: M5ConditionSpec(
        M5Condition.NO_TTT, False, "none", "none", "none"
    ),
    M5Condition.CORRECT_PHASE: M5ConditionSpec(
        M5Condition.CORRECT_PHASE,
        True,
        "phase_window",
        "correct_phase",
        "phase_selected_reference",
    ),
    M5Condition.FULL_VIDEO: M5ConditionSpec(
        M5Condition.FULL_VIDEO,
        True,
        "full_video",
        "all_future",
        "fixed_video_explicit",
    ),
    M5Condition.WRONG_PHASE: M5ConditionSpec(
        M5Condition.WRONG_PHASE,
        True,
        "phase_window",
        "wrong_phase",
        "matched_phase_token_mass",
    ),
    M5Condition.SAME_COUNT_RANDOM: M5ConditionSpec(
        M5Condition.SAME_COUNT_RANDOM,
        True,
        "phase_window",
        "random",
        "matched_phase_token_mass",
    ),
}


@dataclass(frozen=True, slots=True)
class LockedPhaseSelection:
    """One exact retrieval result embedded in the cross-condition lock."""

    video_id: str
    phase_name: str
    span_index: int
    retrieval_score: float

    def __post_init__(self) -> None:
        PhaseSelection(
            self.video_id,
            self.phase_name,
            self.span_index,
            self.retrieval_score,
        )

    def to_phase_selection(
        self,
        *,
        phase_name: str | None = None,
        span_index: int | None = None,
    ) -> PhaseSelection:
        return PhaseSelection(
            self.video_id,
            self.phase_name if phase_name is None else phase_name,
            self.span_index if span_index is None else span_index,
            self.retrieval_score,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "phase_name": self.phase_name,
            "span_index": self.span_index,
            "retrieval_score": self.retrieval_score,
        }


@dataclass(frozen=True, slots=True)
class M5ExperimentLock:
    """Fields that may not vary between paired M5 conditions."""

    checkpoint_id: str
    suite: str
    task_id: int
    init_state_id: int
    action_seed: int
    max_policy_steps: int
    num_wait_steps: int
    action_chunk_size: int
    trigger_policy_step: int
    diagnosed_phase: str
    train_selections: tuple[LockedPhaseSelection, ...]
    validation_selections: tuple[LockedPhaseSelection, ...]
    wrong_phase_name: str
    wrong_phase_span_index: int
    num_frames: int
    tubelet_size: int
    update_steps: int
    learning_rate: float
    random_token_seed: int
    contact_perturbation_mode: ContactPerturbationLockMode = "none"
    contact_perturbation_steps: int = 0
    split_protocol: Literal["held_out_video"] = "held_out_video"
    wrong_phase_offset_frames: int | None = None
    selection_protocol: str = "embedding_retrieval"

    def __post_init__(self) -> None:
        for name in ("checkpoint_id", "suite", "diagnosed_phase", "wrong_phase_name"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a non-empty string")
        for name in (
            "task_id",
            "init_state_id",
            "action_seed",
            "num_wait_steps",
            "trigger_policy_step",
            "wrong_phase_span_index",
            "random_token_seed",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in (
            "max_policy_steps",
            "action_chunk_size",
            "num_frames",
            "tubelet_size",
            "update_steps",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_frames % self.tubelet_size:
            raise ValueError("num_frames must be divisible by tubelet_size")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if self.selection_protocol not in {"embedding_retrieval", "fixed_order_engineering_smoke"}:
            raise ValueError("unsupported source selection protocol")
        if self.wrong_phase_offset_frames is not None:
            from metattt.evaluation.phase_controls import TEMPORAL_OFFSET_PHASE

            offset = self.wrong_phase_offset_frames
            if not isinstance(offset, int) or isinstance(offset, bool) or offset == 0:
                raise ValueError("wrong-phase offset must be a non-zero integer")
            if self.wrong_phase_name != TEMPORAL_OFFSET_PHASE or self.wrong_phase_span_index != 0:
                raise ValueError("temporal offset requires the reserved control phase and span 0")
        if self.wrong_phase_name == self.diagnosed_phase:
            raise ValueError("wrong_phase_name must differ from diagnosed_phase")
        if not self.train_selections or not self.validation_selections:
            raise ValueError("held-out-video locking requires train and validation videos")
        selections = self.train_selections + self.validation_selections
        if any(item.phase_name != self.diagnosed_phase for item in selections):
            raise ValueError("all locked retrieval selections must match diagnosed_phase")
        video_ids = [item.video_id for item in selections]
        if len(set(video_ids)) != len(video_ids):
            raise ValueError("locked retrieval selections must contain unique videos")
        train_ids = {item.video_id for item in self.train_selections}
        validation_ids = {item.video_id for item in self.validation_selections}
        if train_ids & validation_ids:
            raise ValueError("train and validation videos must be disjoint")
        if self.trigger_policy_step >= self.max_policy_steps:
            raise ValueError("trigger_policy_step must be inside the policy horizon")
        if self.contact_perturbation_mode not in {
            "none",
            "hold_closed_after_contact",
            "hold_open_after_contact",
            "hold_open_after_contact_and_stable_grasp",
        }:
            raise ValueError("unsupported contact perturbation mode in experiment lock")
        if (
            not isinstance(self.contact_perturbation_steps, int)
            or isinstance(self.contact_perturbation_steps, bool)
            or self.contact_perturbation_steps < 0
        ):
            raise ValueError(
                "contact_perturbation_steps must be a non-negative integer"
            )
        if (
            self.contact_perturbation_mode == "none"
            and self.contact_perturbation_steps != 0
        ):
            raise ValueError(
                "contact perturbation steps must be zero when lock mode is none"
            )
        if (
            self.contact_perturbation_mode != "none"
            and self.contact_perturbation_steps <= 0
        ):
            raise ValueError(
                "enabled contact perturbation in experiment lock requires positive steps"
            )

    @classmethod
    def from_retrieval(
        cls,
        results: Sequence[RetrievedPhaseSpan],
        *,
        validation_video_count: int = 1,
        **kwargs: Any,
    ) -> "M5ExperimentLock":
        records = tuple(results)
        if not isinstance(validation_video_count, int) or validation_video_count <= 0:
            raise ValueError("validation_video_count must be a positive integer")
        if len(records) <= validation_video_count:
            raise ValueError("retrieval must leave at least one training video")
        locked = tuple(
            LockedPhaseSelection(
                result.video_id,
                result.phase_name,
                result.span_index,
                result.retrieval_score,
            )
            for result in records
        )
        return cls(
            train_selections=locked[:-validation_video_count],
            validation_selections=locked[-validation_video_count:],
            **kwargs,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "suite": self.suite,
            "task_id": self.task_id,
            "init_state_id": self.init_state_id,
            "action_seed": self.action_seed,
            "max_policy_steps": self.max_policy_steps,
            "num_wait_steps": self.num_wait_steps,
            "action_chunk_size": self.action_chunk_size,
            "trigger_policy_step": self.trigger_policy_step,
            "diagnosed_phase": self.diagnosed_phase,
            "train_selections": [item.as_dict() for item in self.train_selections],
            "validation_selections": [
                item.as_dict() for item in self.validation_selections
            ],
            "wrong_phase_name": self.wrong_phase_name,
            "wrong_phase_span_index": self.wrong_phase_span_index,
            "num_frames": self.num_frames,
            "tubelet_size": self.tubelet_size,
            "update_steps": self.update_steps,
            "learning_rate": self.learning_rate,
            "random_token_seed": self.random_token_seed,
            "contact_perturbation_mode": self.contact_perturbation_mode,
            "contact_perturbation_steps": self.contact_perturbation_steps,
            "split_protocol": self.split_protocol,
            # Preserve historical lock hashes for the unmodified legacy protocol.
            **({"wrong_phase_offset_frames": self.wrong_phase_offset_frames}
               if self.wrong_phase_offset_frames is not None else {}),
            **({"selection_protocol": self.selection_protocol}
               if self.selection_protocol != "embedding_retrieval" else {}),
        }

    @property
    def lock_id(self) -> str:
        payload = json.dumps(
            self.as_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class M5ConditionBatches:
    """Condition-specific update data plus common held-out validation data."""

    condition: M5Condition
    spec: M5ConditionSpec
    lock_id: str
    train_batch: PhaseTokenBatch | None
    validation_batch: PhaseTokenBatch | None
    reference_train_token_mass: tuple[float, ...]
    actual_train_token_mass: tuple[float, ...]
    validation_token_mass: tuple[float, ...]
    reference_overlap_mass: tuple[float, ...] | None
    train_windows: tuple[dict[str, Any], ...]
    validation_windows: tuple[dict[str, Any], ...]

    def as_report_dict(self) -> dict[str, Any]:
        train_mask = (
            None
            if self.train_batch is None
            else self.train_batch.phase_token_mask.detach().cpu().tolist()
        )
        validation_mask = (
            None
            if self.validation_batch is None
            else self.validation_batch.phase_token_mask.detach().cpu().tolist()
        )
        return {
            "condition": self.condition.value,
            "adapts": self.spec.adapts,
            "sampling_scope": self.spec.sampling_scope,
            "mask_rule": self.spec.mask_rule,
            "token_budget_protocol": self.spec.token_budget_protocol,
            "lock_id": self.lock_id,
            "train_video_ids": (
                [] if self.train_batch is None else list(self.train_batch.video_id)
            ),
            "validation_video_ids": (
                []
                if self.validation_batch is None
                else list(self.validation_batch.video_id)
            ),
            "reference_train_token_mass": list(self.reference_train_token_mass),
            "actual_train_token_mass": list(self.actual_train_token_mass),
            "validation_token_mass": list(self.validation_token_mass),
            "reference_overlap_mass": (
                None
                if self.reference_overlap_mass is None
                else list(self.reference_overlap_mass)
            ),
            "train_token_mask": train_mask,
            "validation_token_mask": validation_mask,
            "train_windows": list(self.train_windows),
            "validation_windows": list(self.validation_windows),
        }


def _selection_tuple(
    locked: Sequence[LockedPhaseSelection],
    *,
    phase_name: str | None = None,
    span_index: int | None = None,
) -> tuple[PhaseSelection, ...]:
    return tuple(
        item.to_phase_selection(phase_name=phase_name, span_index=span_index)
        for item in locked
    )


def _build_batch(
    manifest: PhaseManifest,
    selections: Sequence[PhaseSelection],
    decoder: VideoDecoder,
    window_config: PhaseWindowConfig,
    collator: PhaseVideoCollator,
    *,
    sampling_scope: Literal["phase_window", "full_video"],
) -> tuple[PhaseTokenBatch, tuple[dict[str, Any], ...]]:
    dataset = PhaseVideoDataset(
        manifest,
        selections,
        decoder,
        window_config,
        sampling_scope=sampling_scope,
    )
    experiences = tuple(dataset[index] for index in range(len(dataset)))
    batch = collator(experiences)
    windows = tuple(_experience_window(item) for item in experiences)
    return batch, windows


def _experience_window(item: RetrievedPhaseExperience) -> dict[str, Any]:
    frames = tuple(item.metadata["sampled_original_frames"])
    frame_mask = item.phase_frame_mask.detach().cpu().tolist()
    return {
        "video_id": item.video_id,
        "phase_name": item.phase_name,
        "span_index": item.metadata["span_index"],
        "sampling_scope": item.metadata["sampling_scope"],
        **({key: item.metadata[key] for key in (
            "control_protocol", "offset_frames", "reference_phase",
            "reference_span_index", "reference_start_frame", "reference_end_frame",
        )} if "control_protocol" in item.metadata else {}),
        "sampled_original_frames": list(frames),
        "phase_frame_mask": frame_mask,
        "selected_original_frames": [
            frame for frame, weight in zip(frames, frame_mask) if weight > 0
        ],
    }


def _clone_batch_with_mask(batch: PhaseTokenBatch, mask: Tensor) -> PhaseTokenBatch:
    return PhaseTokenBatch(
        video=batch.video,
        phase_token_mask=mask,
        retrieval_weight=batch.retrieval_weight,
        lang=batch.lang,
        video_id=batch.video_id,
    )


def _cap_candidate_mask_to_reference_mass(
    candidate_mask: Tensor,
    reference_mask: Tensor,
) -> Tensor:
    """Use candidate-only token weights while matching reference mass per video."""

    if candidate_mask.shape != reference_mask.shape:
        raise ValueError("candidate and reference masks must have the same shape")
    output = torch.zeros_like(candidate_mask)
    for row in range(candidate_mask.shape[0]):
        remaining = float(reference_mask[row].sum().detach().cpu())
        capacity = float(candidate_mask[row].sum().detach().cpu())
        if capacity + 1e-7 < remaining:
            raise ValueError(
                f"candidate token mass {capacity} cannot match reference mass {remaining} "
                f"for batch row {row}"
            )
        for column in (candidate_mask[row] > 0).nonzero(as_tuple=False).flatten():
            if remaining <= 1e-7:
                break
            available = float(candidate_mask[row, column].detach().cpu())
            take = min(available, remaining)
            output[row, column] = take
            remaining -= take
        if remaining > 1e-6:
            raise RuntimeError("candidate mask allocation did not preserve token mass")
    return output


def matched_random_token_mask(reference_mask: Tensor, *, seed: int) -> Tensor:
    """Sample a deterministic random temporal mask with identical row mass."""

    if reference_mask.ndim != 2:
        raise ValueError("reference_mask must have shape [batch, time]")
    if not torch.isfinite(reference_mask).all():
        raise ValueError("reference_mask must contain only finite values")
    if ((reference_mask < 0) | (reference_mask > 1)).any():
        raise ValueError("reference_mask values must be in [0, 1]")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    result = torch.zeros_like(reference_mask)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    for row in range(reference_mask.shape[0]):
        remaining = float(reference_mask[row].sum().detach().cpu())
        if remaining <= 0:
            raise ValueError(f"reference row {row} has no selected token mass")
        order = torch.randperm(reference_mask.shape[1], generator=generator)
        for column in order.tolist():
            if remaining <= 1e-7:
                break
            take = min(1.0, remaining)
            result[row, column] = take
            remaining -= take
        if remaining > 1e-6:
            raise RuntimeError("random mask allocation did not preserve token mass")
    return result.to(reference_mask.device)


def _mass(mask: Tensor) -> tuple[float, ...]:
    return tuple(float(value) for value in mask.detach().float().sum(dim=1).cpu())


def _overlap(left: Tensor, right: Tensor) -> tuple[float, ...]:
    return _mass(torch.minimum(left, right))


def build_m5_condition_batches(
    lock: M5ExperimentLock,
    condition: M5Condition | str,
    *,
    manifest: PhaseManifest,
    decoder: VideoDecoder,
    window_config: PhaseWindowConfig,
    collator: PhaseVideoCollator,
) -> M5ConditionBatches:
    """Materialize one condition without changing any locked experiment field."""

    condition = M5Condition(condition)
    spec = M5_CONDITION_SPECS[condition]
    if window_config.num_frames != lock.num_frames:
        raise ValueError("window num_frames does not match the experiment lock")
    if collator.tubelet_size != lock.tubelet_size:
        raise ValueError("collator tubelet_size does not match the experiment lock")

    if condition is M5Condition.NO_TTT:
        return M5ConditionBatches(
            condition=condition,
            spec=spec,
            lock_id=lock.lock_id,
            train_batch=None,
            validation_batch=None,
            reference_train_token_mass=(),
            actual_train_token_mass=(),
            validation_token_mass=(),
            reference_overlap_mass=None,
            train_windows=(),
            validation_windows=(),
        )

    correct_train, correct_train_windows = _build_batch(
        manifest,
        _selection_tuple(lock.train_selections),
        decoder,
        window_config,
        collator,
        sampling_scope="phase_window",
    )
    validation, validation_windows = _build_batch(
        manifest,
        _selection_tuple(lock.validation_selections),
        decoder,
        window_config,
        collator,
        sampling_scope="phase_window",
    )
    reference_mask = correct_train.phase_token_mask
    overlap: tuple[float, ...] | None = None

    if condition is M5Condition.CORRECT_PHASE:
        train = correct_train
        train_windows = correct_train_windows
        overlap = _mass(reference_mask)
    elif condition is M5Condition.FULL_VIDEO:
        train, train_windows = _build_batch(
            manifest,
            _selection_tuple(lock.train_selections),
            decoder,
            window_config,
            collator,
            sampling_scope="full_video",
        )
        overlap = None
    elif condition is M5Condition.WRONG_PHASE:
        wrong_manifest = manifest
        if lock.wrong_phase_offset_frames is not None:
            from metattt.evaluation.phase_controls import temporal_offset_manifest

            wrong_manifest = temporal_offset_manifest(
                manifest, _selection_tuple(lock.train_selections),
                offset_frames=lock.wrong_phase_offset_frames, window_config=window_config,
            )
        wrong, train_windows = _build_batch(
            wrong_manifest,
            _selection_tuple(
                lock.train_selections,
                phase_name=lock.wrong_phase_name,
                span_index=lock.wrong_phase_span_index,
            ),
            decoder,
            window_config,
            collator,
            sampling_scope="phase_window",
        )
        train = _clone_batch_with_mask(
            wrong,
            _cap_candidate_mask_to_reference_mass(
                wrong.phase_token_mask, reference_mask
            ),
        )
    else:
        random_mask = matched_random_token_mask(
            reference_mask, seed=lock.random_token_seed
        )
        if torch.equal(random_mask, reference_mask):
            raise ValueError(
                "same-count random mask is identical to the correct-phase mask; "
                "preregister a non-degenerate random_token_seed"
            )
        train = _clone_batch_with_mask(correct_train, random_mask)
        train_windows = correct_train_windows
        overlap = _overlap(random_mask, reference_mask)

    if set(train.video_id) & set(validation.video_id):
        raise RuntimeError("condition construction leaked a training video into validation")
    if condition in {M5Condition.WRONG_PHASE, M5Condition.SAME_COUNT_RANDOM}:
        if not torch.allclose(
            train.phase_token_mask.sum(dim=1),
            reference_mask.sum(dim=1),
            rtol=0,
            atol=1e-6,
        ):
            raise RuntimeError("matched-token condition changed the reference budget")
    return M5ConditionBatches(
        condition=condition,
        spec=spec,
        lock_id=lock.lock_id,
        train_batch=train,
        validation_batch=validation,
        reference_train_token_mass=_mass(reference_mask),
        actual_train_token_mass=_mass(train.phase_token_mask),
        validation_token_mass=_mass(validation.phase_token_mask),
        reference_overlap_mass=overlap,
        train_windows=train_windows,
        validation_windows=validation_windows,
    )
