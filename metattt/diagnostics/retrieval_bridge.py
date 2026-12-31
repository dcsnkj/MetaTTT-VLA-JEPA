"""Safe bridge from an accepted oracle diagnosis to the M3 phase index."""

from __future__ import annotations

from typing import Sequence

from torch import Tensor

from metattt.diagnostics.oracle import OracleDiagnosis
from metattt.memory.retrieval import (
    PhaseRetrievalQuery,
    phase_query_from_failure_context,
)


def phase_query_from_oracle_diagnosis(
    diagnosis: OracleDiagnosis,
    *,
    visual_embedding: Tensor | Sequence[float],
    semantic_embedding: Tensor | Sequence[float] | None = None,
    capability_labels: Sequence[str] = (),
    domain_labels: Sequence[str] = (),
    allowed_sources: Sequence[str] = (),
    allowed_viewpoints: Sequence[str] = (),
    allowed_license_tags: Sequence[str] = (),
    excluded_video_ids: Sequence[str] = (),
) -> PhaseRetrievalQuery:
    """Build a phase query while preserving adaptation/no-op safety gates.

    Baseline experiments may construct arbitrary queries directly through M3.
    The formal oracle path should use this bridge so a rejected diagnosis cannot
    accidentally retrieve videos and a contact failure cannot request another
    phase.
    """

    if not isinstance(diagnosis, OracleDiagnosis):
        raise TypeError("diagnosis must be an OracleDiagnosis")
    context = diagnosis.to_failure_context(require_adaptation=True)
    phase_name = diagnosis.retrieval_phases[0]
    return phase_query_from_failure_context(
        context,
        phase_name=phase_name,
        visual_embedding=visual_embedding,
        semantic_embedding=semantic_embedding,
        capability_labels=capability_labels,
        domain_labels=domain_labels,
        allowed_sources=allowed_sources,
        allowed_viewpoints=allowed_viewpoints,
        allowed_license_tags=allowed_license_tags,
        excluded_video_ids=excluded_video_ids,
    )
