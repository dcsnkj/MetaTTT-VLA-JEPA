"""RoboInter runner integration, without simulator/model dependencies."""
from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch
import yaml

from metattt.data import PhaseSelection, PhaseVideoCollator, build_phase_bank_decoder
from metattt.diagnostics import OracleObservation, OraclePhaseMonitor
from metattt.evaluation.m5_conditions import M5Condition
from metattt.evaluation.m5_pipeline import prepare_m5_condition_from_fixed_selections
from metattt.evaluation.phase_bank_runtime import load_fixed_source_split, resolve_phase_bank_runtime
from metattt.evaluation.phase_controls import TEMPORAL_OFFSET_PHASE, temporal_offset_manifest
from metattt.memory import PhaseManifest

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "robointer_contact_bank"
CONFIG = ROOT / "configs/robointer_contact_v1.yaml"


def _runner():
    name = "robointer_test_m5_runner"
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests/smoke_m5_libero_ttt.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _args(runner, *extra):
    return runner.parse_args([
        "--phase-video-config", str(CONFIG),
        "--fixed-source-selections", str(BANK / "related_train_selections.json"),
        "--held-out-selections", str(BANK / "related_heldout_selections.json"),
        "--output", "unused.json", *extra,
    ])


def _diagnosis():
    monitor = OraclePhaseMonitor(episode_id="episode", instruction="grasp the block")
    monitor.update(OracleObservation(
        episode_id="episode", step_index=0, eef_object_distance=0.01,
        target_contact=True, gripper_closed=False, stable_grasp=False, task_success=False,
    ))
    return monitor.update(OracleObservation(
        episode_id="episode", step_index=1, eef_object_distance=0.02,
        target_contact=False, gripper_closed=False, stable_grasp=False, task_success=False,
    ))


def _legacy_bank(tmp_path):
    bank = tmp_path / "legacy"
    bank.mkdir()
    (bank / "manifest.json").write_text(json.dumps({"videos": [{
        "video_id": "old", "video_path": str(bank / "frames"), "num_frames": 100,
        "fps": 10.0, "instruction": "pick", "phase_spans": [
            {"phase_name": "contact", "start_frame": 40, "end_frame": 44}
        ],
    }]}), encoding="utf-8")
    return bank


def test_legacy_defaults_and_explicit_manifest_remain_supported(tmp_path):
    bank = _legacy_bank(tmp_path)
    spec = resolve_phase_bank_runtime(project_root=tmp_path, bank_dir=bank)
    assert (spec.window.num_frames, spec.window.pre_context_frames, spec.window.post_context_frames) == (8, 4, 4)
    assert spec.decode_size == (256, 256)
    assert spec.as_report_dict()["adaptation_view_protocol"].startswith("repeat_single")
    (bank / "rh20t_contact_phase_manifest.json").write_bytes((bank / "manifest.json").read_bytes())
    with pytest.raises(ValueError, match="one manifest"):
        resolve_phase_bank_runtime(project_root=tmp_path, bank_dir=bank)
    selected = resolve_phase_bank_runtime(project_root=tmp_path, bank_dir=bank, manifest_path=bank / "manifest.json")
    assert selected.manifest_path.name == "manifest.json"


@pytest.mark.skipif(not BANK.is_dir(), reason="real contact bank is not installed")
class TestRealContactBank:
    def test_config_resolves_from_unrelated_cwd_and_real_dual_view_pixels(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        spec = resolve_phase_bank_runtime(project_root=ROOT, bank_dir=None, phase_video_config=Path("configs/robointer_contact_v1.yaml"))
        assert spec.video_root == BANK
        assert spec.manifest_path.name == "rh20t_contact_phase_manifest.json"
        assert spec.as_report_dict()["adaptation_view_protocol"] == "declared_dual_view_primary_and_wrist_mp4"
        decoder = build_phase_bank_decoder(spec.manifest, video_root=spec.video_root, output_size=(32, 32))
        first = next(iter(spec.manifest))
        pixels = decoder(first.video_path, (first.metadata["contact_frame"],))
        assert pixels.shape == (2, 1, 3, 32, 32)
        assert not torch.equal(pixels[0], pixels[1])

    def test_bank_dir_alone_uses_contact_defaults(self):
        spec = resolve_phase_bank_runtime(project_root=ROOT, bank_dir=BANK)
        assert (spec.window.pre_context_frames, spec.window.post_context_frames) == (3, 2)

    @pytest.mark.parametrize("kwargs,match", [
        ({"pre_context_frames": 4}, "requires num_frames"),
        ({"phase_video_config": CONFIG, "pre_context_frames": 4}, "conflicts"),
        ({"num_frames": 10}, "requires num_frames"),
    ])
    def test_contact_window_cannot_silently_revert_to_skipping_contact(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            resolve_phase_bank_runtime(project_root=ROOT, bank_dir=BANK, **kwargs)

    def test_null_decode_size_preserved_and_config_conflicts_fail(self, tmp_path):
        config = yaml.safe_load(CONFIG.read_text("utf-8"))
        settings = config["datasets"]["video_data"]
        settings["decode_size"] = None
        path = tmp_path / "native.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        spec = resolve_phase_bank_runtime(project_root=ROOT, bank_dir=BANK, phase_video_config=path)
        assert spec.decode_size is None
        with pytest.raises(ValueError, match="checkpoint"):
            spec.build_collator(4)
        settings["view_names"] = ["wrist", "primary"]
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        with pytest.raises(ValueError, match="view_names"):
            resolve_phase_bank_runtime(project_root=ROOT, bank_dir=BANK, phase_video_config=path)

    def test_fixed_split_is_four_train_and_all_ten_heldout(self):
        runner = _runner()
        spec, train, validation, report = runner.prepare_phase_bank(_args(runner), ROOT)
        assert len(train) == 4 and len(validation) == 10
        assert set(s.video_id for s in train).isdisjoint(s.video_id for s in validation)
        assert report["dynamic_retrieval_performed"] is False
        assert spec.window.pre_context_frames == 3

    def test_missing_cache_never_silently_falls_back_to_fixed_sources(self):
        runner = _runner()
        args = runner.parse_args(["--phase-video-config", str(CONFIG), "--output", "unused.json"])
        with pytest.raises(FileNotFoundError, match="build real embeddings"):
            runner.prepare_phase_bank(args, ROOT)

    def test_native_wrong_phase_requires_explicit_control(self):
        runner = _runner()
        with pytest.raises(ValueError, match="no native phase"):
            runner.prepare_phase_bank(_args(runner, "--condition", "wrong_phase"), ROOT)
        args = _args(runner, "--condition", "wrong_phase", "--wrong-phase-offset-frames", "-8")
        runner.prepare_phase_bank(args, ROOT)
        assert args.wrong_phase_name == TEMPORAL_OFFSET_PHASE

    def test_fixed_split_rejects_leak_even_beyond_selected_prefix(self, tmp_path):
        manifest = PhaseManifest.load(BANK / "rh20t_contact_phase_manifest.json")
        payload = json.loads((BANK / "related_train_selections.json").read_text("utf-8"))
        held = json.loads((BANK / "related_heldout_selections.json").read_text("utf-8"))
        payload["selections"].append(held["selections"][0])
        path = tmp_path / "leaky.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="disjoint"):
            load_fixed_source_split(manifest, path, BANK / "related_heldout_selections.json", train_count=4)
        with pytest.raises(ValueError, match="manifest split"):
            load_fixed_source_split(manifest, BANK / "related_heldout_selections.json", BANK / "related_train_selections.json")

    def test_all_150_offset_controls_are_nonoverlapping_and_leave_manifest_unchanged(self):
        spec = resolve_phase_bank_runtime(project_root=ROOT, bank_dir=BANK)
        selections = tuple(PhaseSelection(v.video_id, "contact") for v in spec.manifest)
        derived = temporal_offset_manifest(spec.manifest, selections, offset_frames=-8, window_config=spec.window)
        for original in spec.manifest:
            assert not original.spans_for(TEMPORAL_OFFSET_PHASE)
            contact = original.spans_for("contact")[0]
            control = derived[original.video_id].spans_for(TEMPORAL_OFFSET_PHASE)[0]
            assert control.end_frame <= contact.start_frame
            assert control.end_frame - control.start_frame == 3
            assert control.start_frame == contact.start_frame - 8
            assert control.metadata["control_protocol"] == "temporal_offset_not_native_phase"

    @pytest.mark.parametrize("offset", [0, True, -1, -2, -1000, 1000])
    def test_bad_offsets_fail_without_clamping_or_fallback(self, offset):
        spec = resolve_phase_bank_runtime(project_root=ROOT, bank_dir=BANK)
        selection = PhaseSelection(next(iter(spec.manifest)).video_id, "contact")
        with pytest.raises(ValueError):
            temporal_offset_manifest(spec.manifest, (selection,), offset_frames=offset, window_config=spec.window)

    def test_real_pixels_five_conditions_share_lock_and_preserve_phase_budget(self):
        runner = _runner()
        args = _args(runner, "--wrong-phase-offset-frames", "-8", "--fixed-validation-count", "2")
        spec, train, validation, _ = runner.prepare_phase_bank(args, ROOT)
        decoder = build_phase_bank_decoder(spec.manifest, video_root=spec.video_root, output_size=(32, 32))
        common = dict(
            manifest=spec.manifest, train_selections=train, validation_selections=validation,
            decoder=decoder, window_config=spec.window, collator=PhaseVideoCollator(tubelet_size=2),
            checkpoint_id="test-only", suite="libero_spatial", task_id=0, init_state_id=0,
            action_seed=7, max_policy_steps=250, num_wait_steps=10, action_chunk_size=7,
            trigger_policy_step=1, wrong_phase_name=TEMPORAL_OFFSET_PHASE, wrong_phase_span_index=0,
            wrong_phase_offset_frames=-8, update_steps=3, learning_rate=1e-5, random_token_seed=107,
        )
        prepared = {
            condition: prepare_m5_condition_from_fixed_selections(
                _diagnosis(), condition=condition, **common
            )
            for condition in M5Condition
        }
        assert len({item.lock.lock_id for item in prepared.values()}) == 1
        assert prepared[M5Condition.NO_TTT].batches.train_batch is None
        correct = prepared[M5Condition.CORRECT_PHASE]
        assert correct.batches.train_batch.video.shape == (4, 2, 8, 3, 32, 32)
        for condition in (M5Condition.CORRECT_PHASE, M5Condition.WRONG_PHASE, M5Condition.SAME_COUNT_RANDOM):
            assert prepared[condition].batches.actual_train_token_mass == (1.5,) * 4
            assert prepared[condition].batches.validation_token_mass == (1.5,) * 2
        assert prepared[M5Condition.FULL_VIDEO].batches.actual_train_token_mass == (3.0,) * 4
        wrong = prepared[M5Condition.WRONG_PHASE]
        for a, b in zip(correct.batches.train_windows, wrong.batches.train_windows):
            assert set(a["selected_original_frames"]).isdisjoint(b["selected_original_frames"])
            assert b["control_protocol"] == "temporal_offset_not_native_phase"
        assert wrong.as_report_dict()["dynamic_retrieval_performed"] is False
        assert replace(wrong.lock, wrong_phase_offset_frames=-10).lock_id != wrong.lock.lock_id
        assert replace(wrong.lock, selection_protocol="embedding_retrieval").lock_id != wrong.lock.lock_id

    def test_preflight_cli_needs_no_checkpoint_or_simulator(self, monkeypatch, tmp_path):
        runner = _runner()
        output = tmp_path / "preflight.json"
        args = _args(runner, "--bank-preflight-only", "--wrong-phase-offset-frames", "-8", "--output", str(output))
        monkeypatch.setattr(runner, "parse_args", lambda: args)
        runner.main()
        result = json.loads(output.read_text("utf-8"))
        assert result["bank_preflight_passed"]
        assert result["model_loaded"] is False
        assert result["rollout_executed"] is False
        assert len(result["source_selection"]["train_video_ids"]) == 4
        with pytest.raises(FileExistsError):
            runner.main()


def test_registered_m5_manifest_uses_frozen_digest_not_legacy_filename(tmp_path):
    from metattt.scripts.run_m5_registered_study import registered_phase_manifest, sha256_file

    path = tmp_path / "rh20t_contact_phase_manifest.json"
    path.write_text("{}", encoding="utf-8")
    metadata = {"manifest_sha256": sha256_file(path)}
    assert registered_phase_manifest(tmp_path, metadata) == path
    (tmp_path / "manifest.json").write_bytes(path.read_bytes())
    with pytest.raises(RuntimeError, match="ambiguous"):
        registered_phase_manifest(tmp_path, metadata)
    assert registered_phase_manifest(tmp_path, {**metadata, "manifest_file": path.name}) == path
    with pytest.raises(RuntimeError, match="digest mismatch"):
        registered_phase_manifest(tmp_path, {"manifest_sha256": "0" * 64})
    with pytest.raises(ValueError, match="filename"):
        registered_phase_manifest(tmp_path, {**metadata, "manifest_file": "../outside.json"})


def test_stage1_launcher_forwards_the_registered_manifest_path():
    # The launcher's runtime integration requires a C500 environment; this
    # regression checks its command AST rather than executing any worker.
    import ast

    tree = ast.parse((ROOT / "metattt/scripts/run_stage1_registered_study.py").read_text("utf-8"))
    command = next(
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "command" for target in node.targets)
    )
    index = next(i for i, value in enumerate(command.elts) if isinstance(value, ast.Constant) and value.value == "--phase-manifest")
    assert 'registration["phase_manifest_path"]' in ast.unparse(command.elts[index + 1]).replace("'", '"')
