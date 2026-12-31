import numpy as np
import pytest
import torch

from metattt.data import OpenCVFrameDecoder

cv2 = pytest.importorskip("cv2")


def _write_test_video(path, num_frames: int = 6) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (8, 6)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG writer is unavailable")
    try:
        for index in range(num_frames):
            frame = np.full((6, 8, 3), index * 20, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_decoder_reads_requested_indices_resizes_and_duplicates_views(tmp_path) -> None:
    video_path = tmp_path / "clip.avi"
    _write_test_video(video_path)
    decoder = OpenCVFrameDecoder(output_size=(4, 5), num_views=2)

    video = decoder(str(video_path), (1, 3, 5))

    assert video.shape == (2, 3, 3, 4, 5)
    assert video.dtype == torch.uint8
    assert video[0, 0].float().mean() < video[0, 2].float().mean()
    assert video[0].equal(video[1])


def test_decoder_rejects_frame_outside_real_video(tmp_path) -> None:
    video_path = tmp_path / "clip.avi"
    _write_test_video(video_path, num_frames=3)

    with pytest.raises(ValueError, match="outside video"):
        OpenCVFrameDecoder()(str(video_path), (0, 3))
