"""Exact frame decoder for directories of numbered RGB images."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor


class ImageSequenceFrameDecoder:
    """Decode selected PNG/JPEG frames into ``[V,T,C,H,W]`` uint8 tensors.

    ``video_path`` denotes the image directory. The default naming convention
    matches the auditable LIBERO captures produced by
    ``tests/smoke_m4_libero_real.py``.
    """

    def __init__(
        self,
        *,
        frame_pattern: str = "step_{frame_index:04d}.png",
        output_size: int | tuple[int, int] | None = None,
        num_views: int = 1,
        sequence_root: str | Path | None = None,
    ) -> None:
        if not isinstance(frame_pattern, str) or not frame_pattern:
            raise ValueError("frame_pattern must be a non-empty string")
        try:
            probe = frame_pattern.format(frame_index=0)
        except (KeyError, IndexError, ValueError) as error:
            raise ValueError("frame_pattern must format with frame_index") from error
        if Path(probe).is_absolute() or Path(probe).name != probe:
            raise ValueError("frame_pattern must produce a filename, not a path")
        if isinstance(output_size, int):
            output_size = (output_size, output_size)
        if output_size is not None and (
            len(output_size) != 2 or any(size <= 0 for size in output_size)
        ):
            raise ValueError("output_size must be a positive (height, width) pair")
        if not isinstance(num_views, int) or isinstance(num_views, bool) or num_views <= 0:
            raise ValueError("num_views must be a positive integer")
        self.frame_pattern = frame_pattern
        self.output_size = output_size
        self.num_views = num_views
        self.sequence_root = Path(sequence_root) if sequence_root is not None else None

    def _resolve_directory(self, video_path: str) -> Path:
        directory = Path(video_path)
        if not directory.is_absolute() and self.sequence_root is not None:
            directory = self.sequence_root / directory
        return directory

    def __call__(self, video_path: str, frame_indices: tuple[int, ...]) -> Tensor:
        if not frame_indices:
            raise ValueError("frame_indices must not be empty")
        if any(
            not isinstance(index, int) or isinstance(index, bool) or index < 0
            for index in frame_indices
        ):
            raise ValueError("frame_indices must contain non-negative integers")

        try:
            from PIL import Image
        except ImportError as error:
            raise RuntimeError("Pillow is required for image-sequence decoding") from error

        directory = self._resolve_directory(video_path)
        if not directory.is_dir():
            raise RuntimeError(f"image-sequence directory does not exist: {directory}")
        decoded: list[np.ndarray] = []
        for frame_index in frame_indices:
            filename = self.frame_pattern.format(frame_index=frame_index)
            if Path(filename).is_absolute() or Path(filename).name != filename:
                raise ValueError("frame_pattern produced an unsafe path")
            frame_path = directory / filename
            if not frame_path.is_file():
                raise ValueError(f"image frame does not exist: {frame_path}")
            with Image.open(frame_path) as image:
                image = image.convert("RGB")
                if self.output_size is not None:
                    height, width = self.output_size
                    image = image.resize((width, height), Image.Resampling.BILINEAR)
                decoded.append(np.asarray(image, dtype=np.uint8).copy())

        video = torch.from_numpy(np.stack(decoded)).permute(0, 3, 1, 2).contiguous()
        return video.unsqueeze(0).repeat(self.num_views, 1, 1, 1, 1)


class MultiViewImageSequenceFrameDecoder:
    """Decode distinct, aligned image subdirectories into ``[V,T,C,H,W]``."""

    def __init__(
        self,
        view_names: Sequence[str],
        *,
        frame_pattern: str = "{frame_index:06d}.png",
        output_size: int | tuple[int, int] | None = None,
        sequence_root: str | Path | None = None,
    ) -> None:
        names = tuple(view_names)
        if not names:
            raise ValueError("view_names must not be empty")
        if len(set(names)) != len(names):
            raise ValueError("view_names must be unique")
        for name in names:
            if not isinstance(name, str) or not name or Path(name).name != name:
                raise ValueError("view_names must contain safe directory names")
        self.view_names = names
        self.sequence_root = Path(sequence_root) if sequence_root is not None else None
        self.decoder = ImageSequenceFrameDecoder(
            frame_pattern=frame_pattern,
            output_size=output_size,
            num_views=1,
        )

    def __call__(self, video_path: str, frame_indices: tuple[int, ...]) -> Tensor:
        episode_root = Path(video_path)
        if not episode_root.is_absolute() and self.sequence_root is not None:
            episode_root = self.sequence_root / episode_root
        decoded = [
            self.decoder(str(episode_root / view_name), frame_indices)
            for view_name in self.view_names
        ]
        return torch.cat(decoded, dim=0)
