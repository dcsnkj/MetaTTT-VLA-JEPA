import numpy as np
import pytest
import torch

from metattt.data import ImageSequenceFrameDecoder, MultiViewImageSequenceFrameDecoder


def _write_frame(path, value: int) -> None:
    from PIL import Image

    Image.fromarray(np.full((3, 4, 3), value, dtype=np.uint8)).save(path)


def test_image_sequence_decoder_preserves_exact_order_and_duplicates(tmp_path) -> None:
    for index, value in enumerate((10, 20, 30)):
        _write_frame(tmp_path / f"step_{index:04d}.png", value)
    decoder = ImageSequenceFrameDecoder(num_views=2, output_size=(2, 3))

    video = decoder(str(tmp_path), (2, 0, 2))

    assert video.shape == (2, 3, 3, 2, 3)
    assert video.dtype == torch.uint8
    assert video[0, :, 0, 0, 0].tolist() == [30, 10, 30]
    assert video[0].equal(video[1])


def test_image_sequence_decoder_reports_missing_frames(tmp_path) -> None:
    decoder = ImageSequenceFrameDecoder()
    with pytest.raises(ValueError, match="does not exist"):
        decoder(str(tmp_path), (7,))


def test_image_sequence_decoder_rejects_path_generating_pattern() -> None:
    with pytest.raises(ValueError, match="filename"):
        ImageSequenceFrameDecoder(frame_pattern="frames/step_{frame_index}.png")


def test_multi_view_decoder_reads_distinct_aligned_directories(tmp_path) -> None:
    for view, offset in (("agentview", 10), ("wrist", 100)):
        directory = tmp_path / view
        directory.mkdir()
        for index in range(3):
            _write_frame(directory / f"{index:06d}.png", offset + index)
    decoder = MultiViewImageSequenceFrameDecoder(
        ("agentview", "wrist"),
        output_size=(2, 3),
    )

    video = decoder(str(tmp_path), (2, 0))

    assert video.shape == (2, 2, 3, 2, 3)
    assert video[:, :, 0, 0, 0].tolist() == [[12, 10], [102, 100]]
    assert not video[0].equal(video[1])


def test_multi_view_decoder_rejects_duplicate_or_unsafe_views() -> None:
    with pytest.raises(ValueError, match="unique"):
        MultiViewImageSequenceFrameDecoder(("agentview", "agentview"))
    with pytest.raises(ValueError, match="safe directory"):
        MultiViewImageSequenceFrameDecoder(("../wrist",))
