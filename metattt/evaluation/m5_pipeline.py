"""Accepted diagnosis to condition-locked M5 adaptation data."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from metattt.data.phase_video_dataset import PhaseSelection, PhaseVideoCollator, VideoDecoder
from metattt.data.phase_window import PhaseWindowConfig
from metattt.diagnostics import OracleDiagnosis, phase_query_from_oracle_diagnosis
from metattt.evaluation.m5_conditions import (
    M5Condition,
    M5ConditionBatches,
    M5ExperimentLock,
    build_m5_condition_batches,
)
from metattt.memory import (
    PhaseManifest,
    PhaseEmbeddingKey,
    PhaseEmbeddingIndex,
    PhaseEncoderBatch,
    PhaseEncoderOutput,
    PhaseRetrievalConfig,
    PhaseRetrievalQuery,
    RetrievedPhaseSpan,
)


def encode_m5_query_video(
    video: Tensor,
    *,
    phase_name: str,
    instruction: str,
    encoder: Callable[[PhaseEncoderBatch], PhaseEncoderOutput],
) -> Tensor:
    """Encode the recent robot clip with the same phase-vector contract as M3.

    ``video`` is one or more views in ``[V,T,C,H,W]`` form. Every supplied
    frame contributes to the query vector; phase filtering still happens in
    the bank lookup and is enforced again by the condition token mask.
    """

    if video.ndim != 5:
        raise ValueError("query video must have shape [views, time, channels, height, width]")
    if video.shape[0] <= 0 or video.shape[1] <= 0 or video.shape[2] != 3:
        raise ValueError("query video must contain RGB frames and at least one view/time step")
    if not phase_name or not instruction:
        raise ValueError("phase_name and instruction must be non-empty")
    batch = PhaseEncoderBatch(
        video=video.unsqueeze(0),
        phase_frame_mask=torch.ones((1, video.shape[1]), dtype=torch.float32),
        keys=(PhaseEmbeddingKey("live-query", phase_name, 0),),
        instructions=(instruction,),
        metadata=({"source": "live_robot_history"},),
    )
    with torch.inference_mode():
        output = encoder(batch)
    if not isinstance(output, PhaseEncoderOutput):
        raise TypeError("query encoder must return PhaseEncoderOutput")
    output.validate(1)
    return output.visual_embeddings[0].detach().to(device="cpu", dtype=torch.float32)


@dataclass(frozen=True, slots=True)
class PreparedM5Condition:
    """Auditable output of diagnosis, retrieval, locking, and token planning."""

    query: PhaseRetrievalQuery
    retrieval_results: tuple[RetrievedPhaseSpan, ...]
    lock: M5ExperimentLock
    batches: M5ConditionBatches

    def as_report_dict(self) -> dict[str, Any]:
        return {
            "query": {
                "phase_name": self.query.phase_name,
                "visual_embedding_dimension": self.query.visual_embedding.numel(),
                "visual_embedding_norm": float(self.query.visual_embedding.norm()),
                "object_labels": list(self.query.object_labels),
                "action_labels": list(self.query.action_labels),
                "failure_types": list(self.query.failure_types),
                "capability_labels": list(self.query.capability_labels),
                "domain_labels": list(self.query.domain_labels),
                "excluded_video_ids": list(self.query.excluded_video_ids),
            },
            "retrieval_results": [
                result.as_selection_dict() for result in self.retrieval_results
            ],
            "experiment_lock": {
                "lock_id": self.lock.lock_id,
                **self.lock.as_dict(),
            },
            "condition_data": self.batches.as_report_dict(),
        }


def prepare_m5_condition_from_diagnosis(
    diagnosis: OracleDiagnosis,
    *,
    condition: M5Condition | str,
    query_visual_embedding: Tensor | Sequence[float],
    index: PhaseEmbeddingIndex,
    retrieval_config: PhaseRetrievalConfig,
    decoder: VideoDecoder,
    window_config: PhaseWindowConfig,
    collator: PhaseVideoCollator,
    checkpoint_id: str,
    suite: str,
    task_id: int,
    init_state_id: int,
    action_seed: int,
    max_policy_steps: int,
    num_wait_steps: int,
    action_chunk_size: int,
    trigger_policy_step: int,
    wrong_phase_name: str,
    wrong_phase_span_index: int,
    update_steps: int,
    learning_rate: float,
    random_token_seed: int,
    contact_perturbation_mode: str = "none",
    contact_perturbation_steps: int = 0,
    validation_video_count: int = 1,
    wrong_phase_offset_frames: int | None = None,
    capability_labels: Sequence[str] = (),
    domain_labels: Sequence[str] = (),
    allowed_sources: Sequence[str] = (),
    allowed_viewpoints: Sequence[str] = (),
    allowed_license_tags: Sequence[str] = (),
    excluded_video_ids: Sequence[str] = (),
) -> PreparedM5Condition:
    """Execute the strict M4 -> M3 -> condition-plan bridge.

    ``phase_query_from_oracle_diagnosis`` rejects a no-op diagnosis before the
    bank is touched.  Retrieval then hard-filters the diagnosed phase, and the
    exact ranked result is frozen into a lock shared by all paired conditions.
    """

    query = phase_query_from_oracle_diagnosis(
        diagnosis,
        visual_embedding=query_visual_embedding,
        capability_labels=capability_labels,
        domain_labels=domain_labels,
        allowed_sources=allowed_sources,
        allowed_viewpoints=allowed_viewpoints,
        allowed_license_tags=allowed_license_tags,
        excluded_video_ids=excluded_video_ids,
    )
    results = index.search(query, retrieval_config)
    if not results:
        raise LookupError(
            f"accepted diagnosis found no eligible {query.phase_name!r} videos"
        )
    if any(result.phase_name != query.phase_name for result in results):
        raise RuntimeError("retrieval returned a phase outside the diagnosis gate")

    lock = M5ExperimentLock.from_retrieval(
        results,
        validation_video_count=validation_video_count,
        checkpoint_id=checkpoint_id,
        suite=suite,
        task_id=task_id,
        init_state_id=init_state_id,
        action_seed=action_seed,
        max_policy_steps=max_policy_steps,
        num_wait_steps=num_wait_steps,
        action_chunk_size=action_chunk_size,
        trigger_policy_step=trigger_policy_step,
        diagnosed_phase=query.phase_name,
        wrong_phase_name=wrong_phase_name,
        wrong_phase_span_index=wrong_phase_span_index,
        wrong_phase_offset_frames=wrong_phase_offset_frames,
        num_frames=window_config.num_frames,
        tubelet_size=collator.tubelet_size,
        update_steps=update_steps,
        learning_rate=learning_rate,
        random_token_seed=random_token_seed,
        contact_perturbation_mode=contact_perturbation_mode,
        contact_perturbation_steps=contact_perturbation_steps,
    )
    batches = build_m5_condition_batches(
        lock,
        condition,
        manifest=index.manifest,
        decoder=decoder,
        window_config=window_config,
        collator=collator,
    )
    return PreparedM5Condition(query, results, lock, batches)


@dataclass(frozen=True, slots=True)
class PreparedFixedM5Condition:
    """Explicit engineering source selection with no fabricated retrieval score."""

    lock: M5ExperimentLock
    batches: M5ConditionBatches

    def as_report_dict(self) -> dict[str, Any]:
        return {
            "source_selection_mode": "fixed_order_engineering_smoke",
            "dynamic_retrieval_performed": False,
            "retrieval_results": None,
            "fixed_source_selections": {
                "train": [s.as_dict() for s in self.lock.train_selections],
                "held_out": [s.as_dict() for s in self.lock.validation_selections],
            },
            "experiment_lock": {"lock_id": self.lock.lock_id, **self.lock.as_dict()},
            "condition_data": self.batches.as_report_dict(),
        }


def prepare_m5_condition_from_fixed_selections(
    diagnosis: OracleDiagnosis,
    *,
    condition: M5Condition | str,
    manifest: PhaseManifest,
    train_selections: Sequence[PhaseSelection],
    validation_selections: Sequence[PhaseSelection],
    decoder: VideoDecoder,
    window_config: PhaseWindowConfig,
    collator: PhaseVideoCollator,
    **lock_fields: Any,
) -> PreparedFixedM5Condition:
    """Use a predeclared disjoint split, still gated by an accepted diagnosis.

    This is deliberately separate from the embedding-retrieval method: a
    batch size is not Top-K retrieval and this path makes no such claim.
    """

    from metattt.evaluation.m5_conditions import LockedPhaseSelection

    if not isinstance(diagnosis, OracleDiagnosis):
        raise TypeError("diagnosis must be an OracleDiagnosis")
    diagnosis.to_failure_context(require_adaptation=True)
    lock = M5ExperimentLock(
        train_selections=tuple(
            LockedPhaseSelection(s.video_id, s.phase_name, s.span_index, s.retrieval_score)
            for s in train_selections
        ),
        validation_selections=tuple(
            LockedPhaseSelection(s.video_id, s.phase_name, s.span_index, s.retrieval_score)
            for s in validation_selections
        ),
        diagnosed_phase=diagnosis.phase_name,
        num_frames=window_config.num_frames,
        tubelet_size=collator.tubelet_size,
        selection_protocol="fixed_order_engineering_smoke",
        **lock_fields,
    )
    batches = build_m5_condition_batches(
        lock, condition, manifest=manifest, decoder=decoder,
        window_config=window_config, collator=collator,
    )
    return PreparedFixedM5Condition(lock, batches)
