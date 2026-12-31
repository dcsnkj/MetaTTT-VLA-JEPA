"""Bridge frozen Stage 1 source-video plans into phase-window datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from metattt.data.phase_video_dataset import (
    PhaseSelection,
    PhaseVideoCollator,
    PhaseVideoDataset,
    VideoDecoder,
)
from metattt.data.phase_window import PhaseWindowConfig
from metattt.evaluation.stage1_selection import (
    Stage1SelectionCondition,
    Stage1SelectionPlan,
)
from metattt.memory import PhaseManifest
from metattt.schemas import PhaseTokenBatch


SourceBudgetProtocol = Literal["none", "full_pool", "fixed_k"]


@dataclass(frozen=True, slots=True)
class PreparedStage1SourceCondition:
    condition: str
    adapts: bool
    source_budget_protocol: SourceBudgetProtocol
    train_selections: tuple[PhaseSelection, ...]
    validation_selections: tuple[PhaseSelection, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PreparedStage1ConditionBatches:
    source: PreparedStage1SourceCondition
    train_batch: PhaseTokenBatch | None
    validation_batch: PhaseTokenBatch

    def as_report_dict(self) -> dict[str, Any]:
        return {
            **self.source.as_dict(),
            "train_video_ids": (
                [] if self.train_batch is None else list(self.train_batch.video_id)
            ),
            "validation_video_ids": list(self.validation_batch.video_id),
            "train_token_mass_by_video": (
                []
                if self.train_batch is None
                else self.train_batch.phase_token_mask.sum(dim=1).tolist()
            ),
            "validation_token_mass_by_video": self.validation_batch.phase_token_mask.sum(
                dim=1
            ).tolist(),
            "retrieval_weight_mode": "uniform",
        }


def _phase_selection(
    manifest: PhaseManifest,
    video_id: str,
    *,
    phase_name: str,
    span_index: int,
) -> PhaseSelection:
    video = manifest[video_id]
    spans = video.spans_for(phase_name)
    if span_index >= len(spans):
        raise ValueError(
            f"video {video_id!r} does not contain span {span_index} for phase {phase_name!r}"
        )
    return PhaseSelection(
        video_id=video_id,
        phase_name=phase_name,
        span_index=span_index,
        retrieval_score=0.0,
    )


def prepare_stage1_source_condition(
    manifest: PhaseManifest,
    plan: Stage1SelectionPlan,
    condition: Stage1SelectionCondition | str,
    *,
    phase_name: str,
    span_index: int = 0,
) -> PreparedStage1SourceCondition:
    """Resolve one frozen source condition without running a new retriever.

    The experiment is an oracle source-selection ablation, so the exact video
    IDs come from the preregistered plan.  Retrieval scores are intentionally
    neutral and the downstream collator must use uniform video weighting.
    """

    try:
        normalized = Stage1SelectionCondition(condition)
    except ValueError as error:
        raise ValueError(f"unsupported Stage 1 condition: {condition!r}") from error
    train_ids = plan.selections[normalized.value]
    adapts = normalized is not Stage1SelectionCondition.NO_TTT
    train = tuple(
        _phase_selection(
            manifest,
            video_id,
            phase_name=phase_name,
            span_index=span_index,
        )
        for video_id in train_ids
    )
    validation = tuple(
        _phase_selection(
            manifest,
            video_id,
            phase_name=phase_name,
            span_index=span_index,
        )
        for video_id in plan.validation_video_ids
    )
    if {item.video_id for item in train} & {item.video_id for item in validation}:
        raise ValueError("Stage 1 train and validation videos must be disjoint")
    if adapts and not train:
        raise ValueError("adapting Stage 1 conditions require training videos")
    budget: SourceBudgetProtocol
    if not adapts:
        budget = "none"
    elif normalized is Stage1SelectionCondition.ALL_DATA:
        budget = "full_pool"
    else:
        budget = "fixed_k"
    return PreparedStage1SourceCondition(
        condition=normalized.value,
        adapts=adapts,
        source_budget_protocol=budget,
        train_selections=train,
        validation_selections=validation,
    )


def build_stage1_condition_batches(
    manifest: PhaseManifest,
    plan: Stage1SelectionPlan,
    condition: Stage1SelectionCondition | str,
    *,
    phase_name: str,
    decoder: VideoDecoder,
    window_config: PhaseWindowConfig,
    collator: PhaseVideoCollator,
    span_index: int = 0,
) -> PreparedStage1ConditionBatches:
    """Build exact frozen source batches with correct-phase masks.

    Unlike the M5 token-control study, every adapting Stage 1 condition uses
    the same within-video phase rule.  Only the selected source video IDs vary.
    The held-out validation videos are shared by all six conditions.
    """

    prepared = prepare_stage1_source_condition(
        manifest,
        plan,
        condition,
        phase_name=phase_name,
        span_index=span_index,
    )

    validation_dataset = PhaseVideoDataset(
        manifest,
        prepared.validation_selections,
        decoder,
        window_config,
        sampling_scope="phase_window",
    )
    validation_batch = collator(
        [validation_dataset[index] for index in range(len(validation_dataset))]
    )
    train_batch = None
    if prepared.adapts:
        train_dataset = PhaseVideoDataset(
            manifest,
            prepared.train_selections,
            decoder,
            window_config,
            sampling_scope="phase_window",
        )
        train_batch = collator(
            [train_dataset[index] for index in range(len(train_dataset))]
        )
    return PreparedStage1ConditionBatches(
        source=prepared,
        train_batch=train_batch,
        validation_batch=validation_batch,
    )
