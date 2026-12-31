"""Frame segmentation and transition-boundary metrics for phase diagnosis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from metattt.diagnostics.oracle import PHASE_NAMES


@dataclass(frozen=True, slots=True)
class PhaseClassMetrics:
    phase_name: str
    intersection: int
    union: int
    reference_frames: int
    iou: float
    f1: float


@dataclass(frozen=True, slots=True)
class PhaseSequenceMetrics:
    frame_accuracy: float
    macro_iou: float
    macro_f1: float
    boundary_precision: float
    boundary_recall: float
    boundary_f1: float
    matched_boundaries: int
    predicted_boundaries: int
    reference_boundaries: int
    per_phase: tuple[PhaseClassMetrics, ...]


def _validate_labels(
    values: Sequence[str],
    *,
    name: str,
    allowed: set[str],
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not values:
        raise ValueError(f"{name} must be a non-empty phase sequence")
    result = tuple(values)
    unknown = sorted(set(result) - allowed)
    if unknown:
        raise ValueError(f"{name} contains unknown phases: {unknown}")
    return result


def _boundaries(labels: Sequence[str]) -> tuple[tuple[int, str, str], ...]:
    return tuple(
        (index, labels[index - 1], labels[index])
        for index in range(1, len(labels))
        if labels[index] != labels[index - 1]
    )


def _safe_f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_phase_sequence(
    predicted: Sequence[str],
    reference: Sequence[str],
    *,
    phase_names: Sequence[str] = PHASE_NAMES,
    boundary_tolerance: int = 1,
) -> PhaseSequenceMetrics:
    """Evaluate frame labels and one-to-one, transition-aware boundaries.

    ``macro_iou`` and ``macro_f1`` average phases present in either sequence.
    A predicted boundary matches a reference boundary only when both its left
    and right phase labels agree and its frame index is within the tolerance.
    """

    if not isinstance(boundary_tolerance, int) or isinstance(boundary_tolerance, bool):
        raise ValueError("boundary_tolerance must be an integer")
    if boundary_tolerance < 0:
        raise ValueError("boundary_tolerance must be non-negative")
    names = tuple(phase_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("phase_names must contain unique labels")
    allowed = set(names)
    predicted = _validate_labels(predicted, name="predicted", allowed=allowed)
    reference = _validate_labels(reference, name="reference", allowed=allowed)
    if len(predicted) != len(reference):
        raise ValueError("predicted and reference must have the same length")

    class_metrics: list[PhaseClassMetrics] = []
    for phase_name in names:
        pred_mask = tuple(value == phase_name for value in predicted)
        ref_mask = tuple(value == phase_name for value in reference)
        intersection = sum(p and r for p, r in zip(pred_mask, ref_mask))
        predicted_frames = sum(pred_mask)
        reference_frames = sum(ref_mask)
        union = predicted_frames + reference_frames - intersection
        if union == 0:
            continue
        iou = intersection / union
        denominator = predicted_frames + reference_frames
        f1 = 2 * intersection / denominator if denominator else 1.0
        class_metrics.append(
            PhaseClassMetrics(
                phase_name=phase_name,
                intersection=intersection,
                union=union,
                reference_frames=reference_frames,
                iou=iou,
                f1=f1,
            )
        )

    predicted_boundaries = _boundaries(predicted)
    reference_boundaries = _boundaries(reference)
    unmatched = set(range(len(predicted_boundaries)))
    matches = 0
    for ref_index, ref_left, ref_right in reference_boundaries:
        candidates = [
            index
            for index in unmatched
            if predicted_boundaries[index][1:] == (ref_left, ref_right)
            and abs(predicted_boundaries[index][0] - ref_index) <= boundary_tolerance
        ]
        if candidates:
            match = min(
                candidates,
                key=lambda index: (
                    abs(predicted_boundaries[index][0] - ref_index),
                    predicted_boundaries[index][0],
                ),
            )
            unmatched.remove(match)
            matches += 1

    if not predicted_boundaries and not reference_boundaries:
        boundary_precision = boundary_recall = boundary_f1 = 1.0
    else:
        boundary_precision = matches / len(predicted_boundaries) if predicted_boundaries else 0.0
        boundary_recall = matches / len(reference_boundaries) if reference_boundaries else 0.0
        boundary_f1 = _safe_f1(boundary_precision, boundary_recall)

    return PhaseSequenceMetrics(
        frame_accuracy=sum(p == r for p, r in zip(predicted, reference)) / len(reference),
        macro_iou=sum(metric.iou for metric in class_metrics) / len(class_metrics),
        macro_f1=sum(metric.f1 for metric in class_metrics) / len(class_metrics),
        boundary_precision=boundary_precision,
        boundary_recall=boundary_recall,
        boundary_f1=boundary_f1,
        matched_boundaries=matches,
        predicted_boundaries=len(predicted_boundaries),
        reference_boundaries=len(reference_boundaries),
        per_phase=tuple(class_metrics),
    )
