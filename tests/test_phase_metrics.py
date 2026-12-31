import pytest

from metattt.evaluation import evaluate_phase_sequence


def test_exact_phase_sequence_has_perfect_frame_and_boundary_scores() -> None:
    labels = (
        "approach",
        "approach",
        "contact",
        "contact",
        "manipulate",
        "manipulate",
    )
    metrics = evaluate_phase_sequence(labels, labels)

    assert metrics.frame_accuracy == 1.0
    assert metrics.macro_iou == 1.0
    assert metrics.macro_f1 == 1.0
    assert metrics.boundary_f1 == 1.0
    assert metrics.matched_boundaries == 2


def test_boundary_tolerance_does_not_hide_frame_segmentation_error() -> None:
    reference = (
        "approach",
        "approach",
        "contact",
        "contact",
        "manipulate",
        "manipulate",
    )
    predicted = (
        "approach",
        "approach",
        "approach",
        "contact",
        "manipulate",
        "manipulate",
    )

    tolerant = evaluate_phase_sequence(predicted, reference, boundary_tolerance=1)
    strict = evaluate_phase_sequence(predicted, reference, boundary_tolerance=0)

    assert tolerant.boundary_f1 == 1.0
    assert tolerant.macro_iou < 1.0
    assert tolerant.macro_f1 < 1.0
    assert strict.boundary_f1 == pytest.approx(0.5)


def test_boundary_matching_requires_the_same_phase_transition() -> None:
    reference = ("approach", "approach", "contact", "contact")
    predicted = ("approach", "approach", "engage", "engage")

    metrics = evaluate_phase_sequence(predicted, reference, boundary_tolerance=2)

    assert metrics.matched_boundaries == 0
    assert metrics.boundary_precision == 0.0
    assert metrics.boundary_recall == 0.0
    assert metrics.boundary_f1 == 0.0


def test_constant_sequences_define_perfect_absence_of_boundaries() -> None:
    metrics = evaluate_phase_sequence(
        ("contact", "contact"),
        ("contact", "contact"),
    )
    assert metrics.boundary_precision == 1.0
    assert metrics.boundary_recall == 1.0
    assert metrics.boundary_f1 == 1.0


def test_phase_metrics_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        evaluate_phase_sequence(("contact",), ("contact", "contact"))
    with pytest.raises(ValueError, match="unknown phases"):
        evaluate_phase_sequence(("transport",), ("contact",))
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_phase_sequence(("contact",), ("contact",), boundary_tolerance=-1)
