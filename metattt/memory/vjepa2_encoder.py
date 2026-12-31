"""Concrete V-JEPA2 adapter for phase-masked retrieval embeddings."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor, nn

from metattt.localization import frame_mask_to_token_mask
from metattt.memory.embedding_encoder import PhaseEncoderBatch, PhaseEncoderOutput


class VJEPA2PhaseEncoder:
    """Pool only target-phase tubelets from a frozen V-JEPA2 vision encoder.

    The adapter mirrors VLA-JEPA's verified Hugging Face call path while
    keeping preprocessing injectable for tests. Context frames are encoded so
    they can influence contextual representations, but their zero mask weight
    prevents them from entering the cached phase vector directly.
    """

    def __init__(
        self,
        encoder: nn.Module,
        processor: Callable[..., Mapping[str, Tensor]],
        *,
        tubelet_size: int | None = None,
        semantic_encoder: Callable[[tuple[str, ...]], Tensor] | None = None,
    ) -> None:
        if not isinstance(encoder, nn.Module):
            raise TypeError("encoder must be a torch.nn.Module")
        configured_tubelet = getattr(getattr(encoder, "config", None), "tubelet_size", None)
        if tubelet_size is None:
            tubelet_size = configured_tubelet
        if not isinstance(tubelet_size, int) or tubelet_size <= 0:
            raise ValueError("tubelet_size must be provided or exposed by encoder.config")
        if configured_tubelet is not None and int(configured_tubelet) != tubelet_size:
            raise ValueError("tubelet_size does not match encoder.config.tubelet_size")
        if not callable(processor):
            raise TypeError("processor must be callable")
        if not callable(getattr(encoder, "get_vision_features", None)):
            raise TypeError("encoder must expose get_vision_features")
        self.encoder = encoder
        self.encoder.eval()
        self.processor = processor
        self.tubelet_size = tubelet_size
        self.semantic_encoder = semantic_encoder

    def _encoder_device(self) -> torch.device:
        declared = getattr(self.encoder, "device", None)
        if declared is not None:
            return torch.device(declared)
        try:
            return next(self.encoder.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _preprocess(self, video: Tensor) -> Tensor:
        processed = self.processor(videos=video.detach().cpu(), return_tensors="pt")
        if not isinstance(processed, Mapping) or "pixel_values_videos" not in processed:
            raise ValueError("V-JEPA2 processor must return pixel_values_videos")
        pixels = processed["pixel_values_videos"]
        if not isinstance(pixels, Tensor) or pixels.ndim != 5:
            raise ValueError(
                "pixel_values_videos must have shape [batch, time, channels, height, width]"
            )
        if pixels.shape[0] != 1:
            raise ValueError("processor must return exactly one clip per input video")
        return pixels

    def __call__(self, batch: PhaseEncoderBatch) -> PhaseEncoderOutput:
        batch_size, views, frames, _channels, _height, _width = batch.video.shape
        if frames % self.tubelet_size:
            raise ValueError(
                f"frame count {frames} must be divisible by tubelet_size {self.tubelet_size}"
            )
        clips = [
            self._preprocess(batch.video[batch_index, view_index])
            for batch_index in range(batch_size)
            for view_index in range(views)
        ]
        pixel_values = torch.cat(clips, dim=0).to(self._encoder_device())
        features = self.encoder.get_vision_features(
            pixel_values_videos=pixel_values
        )
        if not isinstance(features, Tensor) or features.ndim != 3:
            raise ValueError("get_vision_features must return [clips, tokens, dimension]")
        if features.shape[0] != batch_size * views:
            raise ValueError("V-JEPA2 feature batch does not match batch times views")

        temporal_steps = frames // self.tubelet_size
        if features.shape[1] % temporal_steps:
            raise ValueError("V-JEPA2 token count is not divisible by temporal steps")
        spatial_tokens = features.shape[1] // temporal_steps
        feature_dimension = features.shape[2]
        features = features.reshape(
            batch_size,
            views,
            temporal_steps,
            spatial_tokens,
            feature_dimension,
        )
        tubelet_mask = frame_mask_to_token_mask(
            batch.phase_frame_mask.to(features.device),
            self.tubelet_size,
            reduction="mean",
            strict=True,
        )
        weights = tubelet_mask[:, None, :, None, None].to(features.dtype)
        numerator = (features * weights).sum(dim=(1, 2, 3))
        denominator = (
            tubelet_mask.sum(dim=1).to(features.dtype)
            * views
            * spatial_tokens
        ).unsqueeze(1)
        if (denominator <= 0).any():
            raise ValueError("phase mask has no mass after V-JEPA2 tubelet alignment")
        visual = numerator / denominator
        semantic = (
            None
            if self.semantic_encoder is None
            else self.semantic_encoder(batch.instructions)
        )
        return PhaseEncoderOutput(visual, semantic)
