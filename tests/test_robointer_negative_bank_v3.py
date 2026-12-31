import json
from pathlib import Path

from metattt.data import load_phase_selections
from metattt.data.phase_window import PhaseWindowConfig, plan_phase_window
from metattt.memory import PhaseManifest
from metattt.scripts.build_robointer_negative_bank_v3 import build
from metattt.scripts.build_robointer_scale_subsets_v3 import stratified_subset


def _row(episode: int, task: str, contact: int) -> dict:
    return {
        "episode_index": episode,
        "task": task,
        "length": contact + 30,
        "contact_frame": contact,
        "primitive_skill": "pick",
        "fps": 10,
    }


def test_v3_builder_uses_noncontact_targets_without_overwriting_v2(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    payload = {
        "schema_version": 2,
        "items": {
            "related_train": [_row(1, "pick block", 50)],
            "related_heldout": [_row(2, "pick block", 55)],
            "harmful": [_row(3, "touch block", 60)],
            "irrelevant": [_row(4, "play drum", 65)],
        },
    }
    source_manifest = source / "contact_bank_manifest_v2.json"
    source_manifest.write_text(json.dumps(payload), encoding="utf-8")
    source_bytes = source_manifest.read_bytes()

    output_dir = tmp_path / "v3"
    outputs = build(source, output_dir)
    assert source_manifest.read_bytes() == source_bytes
    manifest = PhaseManifest.load(outputs["manifest"])
    expected = {
        "related_train_selections_v3.json": ("contact", 1),
        "related_heldout_selections_v3.json": ("contact", 1),
        "harmful_selections_v3.json": ("contact", 1),
        "harmful_noncontact_selections_v3.json": ("noncontact", 1),
        "irrelevant_selections_v3.json": ("noncontact", 1),
    }
    for filename, (phase_name, count) in expected.items():
        selections = load_phase_selections(output_dir / filename)
        assert len(selections) == count
        assert {selection.phase_name for selection in selections} == {phase_name}
        for selection in selections:
            video = manifest[selection.video_id]
            plan = plan_phase_window(
                video,
                selection.phase_name,
                PhaseWindowConfig(
                    num_frames=8,
                    pre_context_frames=3,
                    post_context_frames=2,
                ),
            )
            if phase_name == "noncontact":
                contact = video.spans_for("contact")[0].metadata["contact_frame"]
                assert contact not in plan.original_frame_indices

    audit = json.loads(outputs["audit"].read_text(encoding="utf-8"))
    assert audit["counts"] == {
        "related_train": 1,
        "related_heldout": 1,
        "harmful": 1,
        "harmful_noncontact": 1,
        "irrelevant": 1,
    }


def test_scale_subsets_are_instruction_stratified_and_deterministic() -> None:
    selections = [
        {"video_id": f"{instruction}_{index}", "phase_name": "contact"}
        for instruction in ("a", "b", "c")
        for index in range(4)
    ]
    instructions = {
        row["video_id"]: row["video_id"].split("_")[0] for row in selections
    }
    selected = stratified_subset(selections, instructions, 6)
    counts = {}
    for row in selected:
        instruction = instructions[row["video_id"]]
        counts[instruction] = counts.get(instruction, 0) + 1
    assert counts == {"a": 2, "b": 2, "c": 2}
    assert selected == stratified_subset(selections, instructions, 6)
