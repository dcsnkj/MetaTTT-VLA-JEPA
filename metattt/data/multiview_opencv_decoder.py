"""OpenCV decoder for RoboInter-style multi-view MP4 episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

_RESERVED_DIRECTORY_NAMES = frozenset({"", ".", ".."})


def _is_safe_view_name(name: object) -> bool:
    """Reject anything that could escape the shared episode directory.

    ``Path("..").name`` is ``".."``, so comparing ``Path(name).name`` with
    ``name`` alone would accept parent-directory traversal; reserved names are
    rejected explicitly.
    """

    return (
        isinstance(name, str)
        and name not in _RESERVED_DIRECTORY_NAMES
        and "/" not in name
        and "\\" not in name
        and Path(name).name == name
    )


class MultiViewOpenCVFrameDecoder:
    """Decode sibling per-view MP4 files into [V,T,C,H,W].

    video_path points to one canonical view, normally
    .../primary/episode_<id>.mp4. Other views are resolved by replacing
    the canonical view directory with each name in view_names.
    """

    def __init__(
        self,
        view_names: Sequence[str] = ("primary", "wrist"),
        *,
        canonical_view: str = "primary",
        output_size: int | tuple[int, int] | None = None,
        video_root: str | Path | None = None,
    ) -> None:
        names = tuple(view_names)
        if not names:
            raise ValueError("view_names must not be empty")
        if len(set(names)) != len(names):
            raise ValueError("view_names must be unique")
        if canonical_view not in names:
            raise ValueError("canonical_view must be one of view_names")
        if any(not _is_safe_view_name(name) for name in names):
            raise ValueError("view_names must contain safe directory names")
        if isinstance(output_size, int):
            output_size = (output_size, output_size)
        if output_size is not None and (
            len(output_size) != 2 or any(size <= 0 for size in output_size)
        ):
            raise ValueError("output_size must be a positive (height, width) pair")
        self.view_names = names
        self.canonical_view = canonical_view
        self.output_size = output_size
        self.video_root = Path(video_root) if video_root is not None else None

    def _resolve_canonical(self, video_path: str) -> Path:
        path = Path(video_path)
        if not path.is_absolute() and self.video_root is not None:
            path = self.video_root / path
        return path

    def _resolve_view_paths(self, video_path: str) -> tuple[Path, ...]:
        canonical = self._resolve_canonical(video_path)
        if canonical.parent.name != self.canonical_view:
            raise ValueError(
                f"multi-view video_path must be inside {self.canonical_view!r}; "
                f"got {canonical}"
            )
        shared_root = canonical.parent.parent
        return tuple(
            shared_root / view_name / canonical.name for view_name in self.view_names
        )

    def _decode_single(
        self, path: Path, frame_indices: tuple[int, ...]
    ) -> tuple[Tensor, int]:
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError(
                "OpenCV is required for multi-view video decoding"
            ) from error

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
                    raise ValueError(
                        f"unable to decode frame {frame_index} from {path}"
                    )
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if self.output_size is not None:
                    height, width = self.output_size
                    frame = cv2.resize(
                        frame, (width, height), interpolation=cv2.INTER_AREA
                    )
                decoded.append(frame)
        finally:
            capture.release()

        video = torch.from_numpy(np.stack(decoded)).permute(
            0, 3, 1, 2
        ).contiguous()
        return video, actual_frames

    def __call__(self, video_path: str, frame_indices: tuple[int, ...]) -> Tensor:
        if not frame_indices:
            raise ValueError("frame_indices must not be empty")
        if any(
            not isinstance(index, int) or isinstance(index, bool) or index < 0 for index in frame_indices
        ):
            raise ValueError("frame_indices must contain non-negative integers")

        paths = self._resolve_view_paths(video_path)
        decoded_views: list[Tensor] = []
        frame_counts: set[int] = set()
        for path in paths:
            video, actual_frames = self._decode_single(path, frame_indices)
            decoded_views.append(video)
            if actual_frames > 0:
                frame_counts.add(actual_frames)
        if len(frame_counts) > 1:
            raise ValueError(
                "multi-view videos must have identical frame counts: "
                f"{sorted(frame_counts)}"
            )
        return torch.stack(decoded_views, dim=0)
