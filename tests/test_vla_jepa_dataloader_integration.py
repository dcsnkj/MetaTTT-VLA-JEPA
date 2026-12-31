import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from accelerate import Accelerator

from metattt import PhaseTokenBatch
from metattt.data import build_phase_video_dataloader, load_phase_selections

cv2 = pytest.importorskip("cv2")


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (8, 6)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG writer is unavailable")
    try:
        for index in range(8):
            writer.write(np.full((6, 8, 3), index * 20, dtype=np.uint8))
    finally:
        writer.release()


def _config(tmp_path: Path) -> SimpleNamespace:
    _write_video(tmp_path / "clip.avi")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "video_id": "cup-contact",
                        "video_path": "clip.avi",
                        "num_frames": 8,
                        "fps": 10.0,
                        "instruction": "grasp the cup",
                        "phase_spans": [
                            {
                                "phase_name": "contact",
                                "start_frame": 2,
                                "end_frame": 4,
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    selection_path = tmp_path / "selections.json"
    selection_path.write_text(
        json.dumps(
            {
                "selections": [
                    {
                        "video_id": "cup-contact",
                        "phase_name": "contact",
                        "retrieval_score": 4.2,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    video_data = SimpleNamespace(
        phase_manifest=str(manifest_path),
        selection_file=str(selection_path),
        num_frames=8,
        tubelet_size=2,
        num_views=2,
        decode_size=(4, 5),
        pre_context_frames=2,
        post_context_frames=4,
        per_device_batch_size=1,
        num_workers=0,
    )
    return SimpleNamespace(
        datasets=SimpleNamespace(video_data=video_data),
        framework=SimpleNamespace(vj2_model=SimpleNamespace(num_frames=8)),
    )


def test_selection_loader_preserves_retrieval_order(tmp_path) -> None:
    path = tmp_path / "selections.jsonl"
    path.write_text(
        '{"video_id":"v2","phase_name":"contact","retrieval_score":2}\n'
        '{"video_id":"v1","phase_name":"contact","retrieval_score":1}\n',
        encoding="utf-8",
    )

    selections = load_phase_selections(path)

    assert [selection.video_id for selection in selections] == ["v2", "v1"]


def test_builder_decodes_phase_batch_in_original_trainer_shape(tmp_path) -> None:
    batch = next(iter(build_phase_video_dataloader(_config(tmp_path))))

    assert isinstance(batch, PhaseTokenBatch)
    assert batch.video.shape == (1, 2, 8, 3, 4, 5)
    assert batch.phase_token_mask.tolist() == [[1.0, 0.0, 0.0]]
    assert batch.retrieval_weight.tolist() == [1.0]
    assert batch.lang == ("grasp the cup",)


def test_original_vla_jepa_factory_routes_to_metattt_loader(tmp_path) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    upstream_root = (
        repository_root
        if (repository_root / "starVLA").exists()
        else repository_root / "VLA-JEPA"
    )
    if not upstream_root.exists():
        pytest.skip("upstream VLA-JEPA checkout is unavailable")
    sys.path.insert(0, str(upstream_root))
    try:
        module = importlib.import_module("starVLA.dataloader")
        batch = next(
            iter(module.build_dataloader(_config(tmp_path), dataset_py="metattt_phase_video"))
        )
    finally:
        sys.path.remove(str(upstream_root))

    assert isinstance(batch, PhaseTokenBatch)
    assert batch.phase_token_mask.tolist() == [[1.0, 0.0, 0.0]]


def test_accelerate_prepare_preserves_phase_batch_contract(tmp_path) -> None:
    loader = build_phase_video_dataloader(_config(tmp_path))
    prepared_loader = Accelerator(cpu=True).prepare(loader)

    batch = next(iter(prepared_loader))

    assert isinstance(batch, PhaseTokenBatch)
    assert batch.video.shape == (1, 2, 8, 3, 4, 5)
    assert batch.phase_token_mask.tolist() == [[1.0, 0.0, 0.0]]
