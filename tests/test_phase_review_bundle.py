import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from metattt.data import MultiViewImageSequenceFrameDecoder, PhaseWindowConfig
from metattt.evaluation import (
    build_blind_phase_review_bundle,
    build_phase_manifest_from_blind_review,
    validate_blind_phase_review_annotations,
)
from metattt.localization import frame_mask_to_token_mask
from metattt.losses import phase_masked_jepa_l1_loss
from metattt.memory import PhaseManifest
from metattt.scripts.build_libero_phase_bank import build_encoder_batches


def _write_inputs(
    tmp_path: Path,
    *,
    missing_wrist: bool = False,
    frame_count: int = 2,
):
    registration = {
        "registration_id": "batch-v1",
        "frozen_inputs": {"expected_phase": "contact"},
        "runs": [
            {
                "run_id": "unit-a",
                "suite": "libero_spatial",
                "task_id": 3,
                "init_state_id": 0,
                "action_seed": 7,
            }
        ],
    }
    registration_path = tmp_path / "registration.json"
    registration_path.write_text(json.dumps(registration), encoding="utf-8")
    report_dir = tmp_path / "reports" / "unit-a"
    for view in ("agentview", "wrist"):
        (report_dir / "capture" / view).mkdir(parents=True)
    trace = []
    for step in range(frame_count):
        Image.new("RGB", (2, 2), color=(10 + step, 0, 0)).save(
            report_dir / "capture" / "agentview" / f"policy_{step:04d}.png"
        )
        if not (missing_wrist and step == 1):
            Image.new("RGB", (2, 2), color=(100 + step, 0, 0)).save(
                report_dir / "capture" / "wrist" / f"policy_{step:04d}.png"
            )
        trace.append(
            {
                "kind": "policy",
                "policy_step": step,
                "phase": "contact",
                "phase_confidence": 0.9,
                "target_contact": True,
                "stable_grasp": False,
                "failure_type": "contact_instability",
                "should_adapt": True,
                "task_predicate": False,
                "reward": 0.0,
                "done": False,
                "input_images": {
                    "agentview": f"agentview/policy_{step:04d}.png",
                    "wrist": f"wrist/policy_{step:04d}.png",
                },
            }
        )
    report = {
        "project_revision": "abc123",
        "condition": "correct_phase",
        "environment": {
            "suite": "libero_spatial",
            "task_id": 3,
            "init_state_id": 0,
            "seed": 7,
            "instruction": "pick up the bowl",
        },
        "trigger": {"required_expected_phase": "contact", "triggered": True},
        "outcome": {"success": False},
        "trace": trace,
    }
    (report_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return registration_path, tmp_path / "reports", report_dir


def test_bundle_hides_source_signals_and_copies_both_views(tmp_path: Path) -> None:
    registration, reports_root, report_dir = _write_inputs(tmp_path)
    output = tmp_path / "review"
    result = build_blind_phase_review_bundle(
        registration,
        reports_root=reports_root,
        output_dir=output,
        blind_salt="private-salt",
    )

    assert result.episode_count == 1
    assert result.frame_count == 2
    public_text = (output / "public" / "manifest.json").read_text(encoding="utf-8")
    for hidden in (
        '"batch-v1"',
        '"condition"',
        '"phase"',
        '"target_contact"',
        '"failure_type"',
        '"should_adapt"',
        '"outcome"',
        '"trigger"',
    ):
        assert hidden not in public_text
    manifest = json.loads(public_text)
    episode = manifest["episodes"][0]
    assert episode["instruction"] == "pick up the bowl"
    assert episode["frame_count"] == 2
    blind_id = episode["blind_episode_id"]
    assert (output / "public" / "episodes" / blind_id / "agentview" / "000001.png").is_file()
    assert (output / "public" / "episodes" / blind_id / "wrist" / "000001.png").is_file()

    private_text = (output / "private_mapping.json").read_text(encoding="utf-8")
    assert '"registration_id": "batch-v1"' in private_text
    assert str((report_dir / "report.json").resolve()) in private_text
    assert "libero_spatial" in private_text
    assert "private-salt" not in private_text


def test_bundle_is_deterministic_for_same_inputs_and_salt(tmp_path: Path) -> None:
    registration, reports_root, _ = _write_inputs(tmp_path)
    first = build_blind_phase_review_bundle(
        registration,
        reports_root=reports_root,
        output_dir=tmp_path / "first",
        blind_salt="same-salt",
    )
    second = build_blind_phase_review_bundle(
        registration,
        reports_root=reports_root,
        output_dir=tmp_path / "second",
        blind_salt="same-salt",
    )

    assert first.bundle_id == second.bundle_id
    assert first.public_manifest_sha256 == second.public_manifest_sha256
    assert first.annotation_template_sha256 == second.annotation_template_sha256


def test_bundle_rejects_registration_report_mismatch(tmp_path: Path) -> None:
    registration, reports_root, report_dir = _write_inputs(tmp_path)
    report_path = report_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["environment"]["task_id"] = 4
    report_path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match registration"):
        build_blind_phase_review_bundle(
            registration,
            reports_root=reports_root,
            output_dir=tmp_path / "review",
            blind_salt="private-salt",
        )
    assert not (tmp_path / "review").exists()


def test_bundle_rejects_missing_view_and_existing_output(tmp_path: Path) -> None:
    registration, reports_root, _ = _write_inputs(tmp_path, missing_wrist=True)
    with pytest.raises(ValueError, match="does not exist"):
        build_blind_phase_review_bundle(
            registration,
            reports_root=reports_root,
            output_dir=tmp_path / "missing-view",
            blind_salt="private-salt",
        )

    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        build_blind_phase_review_bundle(
            registration,
            reports_root=reports_root,
            output_dir=output,
            blind_salt="private-salt",
        )


def _completed_annotations(output: Path) -> Path:
    path = output / "completed_annotations.json"
    payload = json.loads(
        (output / "public" / "annotation_template.json").read_text(encoding="utf-8")
    )
    payload["provenance"].update(
        {
            "annotator": "independent-reviewer-1",
            "annotation_date": "2026-09-06",
            "independent_human_verified": True,
            "source_oracle_seen_before_annotation": False,
            "source_diagnostics_seen_before_annotation": False,
            "paper_use_status": "review_complete",
        }
    )
    for episode in payload["episodes"]:
        episode["reference_segments"] = [
            {
                "phase": "contact",
                "start_step": episode["evaluation_window"]["start_step"],
                "end_step": episode["evaluation_window"]["end_step"],
            }
        ]
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_completed_annotation_gate_validates_integrity(tmp_path: Path) -> None:
    registration, reports_root, _ = _write_inputs(tmp_path)
    output = tmp_path / "review"
    build_blind_phase_review_bundle(
        registration,
        reports_root=reports_root,
        output_dir=output,
        blind_salt="private-salt",
    )
    completed = _completed_annotations(output)

    result = validate_blind_phase_review_annotations(output, completed)

    assert result.approved_for_phase_bank_import is True
    assert result.episode_count == 1
    assert result.frame_count == 2
    assert result.segment_count == 1
    assert result.image_count == 4


def test_completed_annotation_gate_rejects_blank_template(tmp_path: Path) -> None:
    registration, reports_root, _ = _write_inputs(tmp_path)
    output = tmp_path / "review"
    build_blind_phase_review_bundle(
        registration,
        reports_root=reports_root,
        output_dir=output,
        blind_salt="private-salt",
    )

    with pytest.raises(ValueError, match="provenance.annotator must be a non-empty string"):
        validate_blind_phase_review_annotations(
            output,
            output / "public" / "annotation_template.json",
        )


def test_completed_annotation_gate_rejects_gapped_segments(tmp_path: Path) -> None:
    registration, reports_root, _ = _write_inputs(tmp_path)
    output = tmp_path / "review"
    build_blind_phase_review_bundle(
        registration,
        reports_root=reports_root,
        output_dir=output,
        blind_salt="private-salt",
    )
    completed = _completed_annotations(output)
    payload = json.loads(completed.read_text(encoding="utf-8"))
    payload["episodes"][0]["reference_segments"][0]["start_step"] = 1
    completed.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="contiguous without gaps or overlaps"):
        validate_blind_phase_review_annotations(output, completed)


def test_completed_annotation_gate_rejects_tampered_image(tmp_path: Path) -> None:
    registration, reports_root, _ = _write_inputs(tmp_path)
    output = tmp_path / "review"
    build_blind_phase_review_bundle(
        registration,
        reports_root=reports_root,
        output_dir=output,
        blind_salt="private-salt",
    )
    completed = _completed_annotations(output)
    manifest = json.loads(
        (output / "public" / "manifest.json").read_text(encoding="utf-8")
    )
    relative = manifest["episodes"][0]["frames"][0]["views"]["agentview"]
    (output / "public" / relative).write_bytes(b"tampered")

    with pytest.raises(ValueError, match="public image SHA-256 mismatch"):
        validate_blind_phase_review_annotations(output, completed)


def test_completed_review_builds_loadable_phase_manifest(tmp_path: Path) -> None:
    registration, reports_root, _ = _write_inputs(tmp_path)
    output = tmp_path / "review"
    build_blind_phase_review_bundle(
        registration,
        reports_root=reports_root,
        output_dir=output,
        blind_salt="private-salt",
    )
    completed = _completed_annotations(output)
    manifest_path = tmp_path / "phase_manifest.json"

    result = build_phase_manifest_from_blind_review(
        output,
        completed,
        manifest_path,
    )
    manifest = PhaseManifest.load(manifest_path)
    video = next(iter(manifest))

    assert result.video_count == 1
    assert result.frame_count == 2
    assert result.phase_span_count == 1
    assert Path(video.video_path).name == video.video_id
    assert video.viewpoint == "multi_view"
    assert video.spans_for("contact")[0].start_frame == 0
    assert video.spans_for("contact")[0].end_frame == 2
    assert video.metadata["required_views"] == ["agentview", "wrist"]
    assert video.metadata["frame_pattern"] == "{frame_index:06d}.png"
    assert video.metadata["decoder"] == "multi_view_image_sequence"
    assert video.metadata["encoded"] is False
    decoded = MultiViewImageSequenceFrameDecoder(
        video.metadata["required_views"],
        frame_pattern=video.metadata["frame_pattern"],
    )(video.video_path, (0, 1))
    assert decoded.shape == (2, 2, 3, 2, 2)
    assert decoded[:, :, 0, 0, 0].tolist() == [[10, 11], [100, 101]]


def test_completed_review_flows_to_dual_view_phase_encoder_batches(
    tmp_path: Path,
) -> None:
    registration, reports_root, _ = _write_inputs(tmp_path, frame_count=8)
    review = tmp_path / "review"
    build_blind_phase_review_bundle(
        registration,
        reports_root=reports_root,
        output_dir=review,
        blind_salt="private-salt",
    )
    completed = _completed_annotations(review)
    annotations = json.loads(completed.read_text(encoding="utf-8"))
    annotations["episodes"][0]["reference_segments"] = [
        {"phase": "approach", "start_step": 0, "end_step": 2},
        {"phase": "contact", "start_step": 2, "end_step": 6},
        {"phase": "release", "start_step": 6, "end_step": 8},
    ]
    completed.write_text(json.dumps(annotations), encoding="utf-8")
    manifest_path = tmp_path / "phase_manifest.json"
    build_phase_manifest_from_blind_review(review, completed, manifest_path)
    manifest = PhaseManifest.load(manifest_path)
    video = next(iter(manifest))
    decoder = MultiViewImageSequenceFrameDecoder(
        video.metadata["required_views"],
        frame_pattern=video.metadata["frame_pattern"],
    )

    batches, windows = build_encoder_batches(
        manifest,
        PhaseWindowConfig(8, 2, 2),
        decoder=decoder,
    )

    assert len(batches) == len(windows) == 3
    contact_index = next(
        index
        for index, batch in enumerate(batches)
        if batch.keys[0].phase_name == "contact"
    )
    contact_batch = batches[contact_index]
    contact_window = windows[contact_index]
    assert contact_batch.video.shape == (1, 2, 8, 3, 2, 2)
    assert contact_batch.video[0, :, :, 0, 0, 0].tolist() == [
        list(range(10, 18)),
        list(range(100, 108)),
    ]
    assert not contact_batch.video[0, 0].equal(contact_batch.video[0, 1])
    assert contact_batch.phase_frame_mask.tolist() == [
        [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    ]
    assert contact_window["target_original_frames"] == [2, 3, 4, 5]
    assert contact_window["context_original_frames"] == [0, 1, 6, 7]

    encoded_mask = frame_mask_to_token_mask(
        contact_batch.phase_frame_mask,
        tubelet_size=2,
    )
    torch.testing.assert_close(encoded_mask, torch.tensor([[0.0, 1.0, 1.0, 0.0]]))
    future_mask = encoded_mask[:, 1:]
    prediction = torch.zeros((1, 3, 1, 1))
    context_only_error = torch.zeros_like(prediction)
    context_only_error[:, -1] = 100.0
    context_loss = phase_masked_jepa_l1_loss(
        prediction,
        context_only_error,
        future_mask,
    )
    torch.testing.assert_close(context_loss.loss, torch.tensor(0.0))
    target_phase_error = context_only_error.clone()
    target_phase_error[:, 0] = 2.0
    target_loss = phase_masked_jepa_l1_loss(
        prediction,
        target_phase_error,
        future_mask,
    )
    assert target_loss.loss.item() > 0


def test_phase_manifest_import_rejects_blank_review_without_output(tmp_path: Path) -> None:
    registration, reports_root, _ = _write_inputs(tmp_path)
    output = tmp_path / "review"
    build_blind_phase_review_bundle(
        registration,
        reports_root=reports_root,
        output_dir=output,
        blind_salt="private-salt",
    )
    manifest_path = tmp_path / "phase_manifest.json"

    with pytest.raises(ValueError, match="provenance.annotator"):
        build_phase_manifest_from_blind_review(
            output,
            output / "public" / "annotation_template.json",
            manifest_path,
        )
    assert not manifest_path.exists()


def test_phase_manifest_import_refuses_existing_output(tmp_path: Path) -> None:
    registration, reports_root, _ = _write_inputs(tmp_path)
    output = tmp_path / "review"
    build_blind_phase_review_bundle(
        registration,
        reports_root=reports_root,
        output_dir=output,
        blind_salt="private-salt",
    )
    completed = _completed_annotations(output)
    manifest_path = tmp_path / "phase_manifest.json"
    manifest_path.write_text("preserve", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        build_phase_manifest_from_blind_review(
            output,
            completed,
            manifest_path,
        )
    assert manifest_path.read_text(encoding="utf-8") == "preserve"
