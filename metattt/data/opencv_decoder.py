"""OpenCV decoder used by the VLA-JEPA phase-video dataloader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor


class OpenCVFrameDecoder:
    """Decode exact original-frame indices into ``[V,T,C,H,W]`` RGB tensors.

    OpenCV is imported lazily so manifest and synthetic-data users do not need
    the dependency. Single-view source videos are duplicated by default because
    the current VLA-JEPA predictor is configured for two views.
    """

    def __init__(
        self,
        *,
        output_size: int | tuple[int, int] | None = None,
        num_views: int = 2,
        video_root: str | Path | None = None,
    ) -> None:
        if isinstance(output_size, int):
            output_size = (output_size, output_size)
        if output_size is not None and (
            len(output_size) != 2 or any(size <= 0 for size in output_size)
        ):
            raise ValueError("output_size must be a positive (height, width) pair")
        if not isinstance(num_views, int) or num_views <= 0:
            raise ValueError("num_views must be a positive integer")
        self.output_size = output_size
        self.num_views = num_views
        self.video_root = Path(video_root) if video_root is not None else None

    def _resolve_path(self, video_path: str) -> Path:
        path = Path(video_path)
        if not path.is_absolute() and self.video_root is not None:
            path = self.video_root / path
        return path

    def __call__(self, video_path: str, frame_indices: tuple[int, ...]) -> Tensor:
        if not frame_indices:
            raise ValueError("frame_indices must not be empty")
        if any(not isinstance(index, int) or index < 0 for index in frame_indices):
            raise ValueError("frame_indices must contain non-negative integers")

        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required for real-video phase decoding") from error

        path = self._resolve_path(video_path)
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"unable to open video: {path}")

        actual_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        decoded: list[np.ndarray] = []
        try:
            for frame_index in frame_indices:
                if actual_frames > 0 and frame_index >= actual_frames:
                    raise ValueError(
                        f"frame index {frame_index} is outside video with "
                        f"{actual_frames} frames: {path}"
                    )
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                success, frame = capture.read()
                if not success:
                    raise ValueError(f"unable to decode frame {frame_index} from {path}")
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if self.output_size is not None:
                    height, width = self.output_size
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                decoded.append(frame)
        finally:
            capture.release()

        video = torch.from_numpy(np.stack(decoded)).permute(0, 3, 1, 2).contiguous()
        return video.unsqueeze(0).repeat(self.num_views, 1, 1, 1, 1)
