"""VLA-JEPA integration helpers that do not import its heavyweight model stack."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from torch import Tensor
from torch.nn import functional as F
from PIL import Image

from metattt.losses import MaskedJEPALossOutput, phase_masked_jepa_l1_loss
from metattt.schemas import PhaseTokenBatch


DEFAULT_VIDEO_COT_PROMPT = (
    "Your task is {instruction}. Infer the temporal dynamics of future frames "
    "{actions}."
)


def _config_value(container: Any, name: str) -> Any | None:
    if container is None:
        return None
    getter = getattr(container, "get", None)
    if callable(getter):
        return getter(name, None)
    return getattr(container, name, None)


def resolve_video_cot_prompt(config: Any) -> str:
    """Return a video-only prompt even for task checkpoints without video data.

    Published VLA-JEPA task checkpoints such as LIBERO omit
    ``datasets.video_data`` because they are packaged for robot evaluation.
    MetaTTT still needs the pretrained video-only prompt when it adapts on
    retrieved human videos, so the missing node must not disable that path.
    """

    datasets = _config_value(config, "datasets")
    video_data = _config_value(datasets, "video_data")
    prompt = _config_value(video_data, "CoT_prompt")
    if prompt is None:
        return DEFAULT_VIDEO_COT_PROMPT
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("datasets.video_data.CoT_prompt must be a non-empty string")
    return prompt


def phase_token_batch_to_vla_examples(batch: PhaseTokenBatch) -> list[dict]:
    """Bridge the MetaTTT batch contract to VLA-JEPA's list-of-dicts API.

    The bridge intentionally emits no ``action`` or ``state`` fields, preserving
    the upstream video-only branch for human demonstrations.
    """

    examples: list[dict] = []
    for index in range(batch.video.shape[0]):
        channels_first = batch.video[index].detach().cpu()
        video = channels_first.permute(0, 1, 3, 4, 2).contiguous().numpy()
        image_array = video[0, 0]
        if image_array.dtype != np.uint8:
            if not np.isfinite(image_array).all() or image_array.min() < 0:
                raise ValueError("VLA-JEPA preview image must contain finite non-negative values")
            maximum = float(image_array.max())
            if maximum <= 1.0:
                image_array = image_array * 255.0
            elif maximum > 255.0:
                raise ValueError("VLA-JEPA preview image values must be in [0, 1] or [0, 255]")
            image_array = np.rint(image_array).astype(np.uint8)

        examples.append(
            {
                "image": [Image.fromarray(image_array)],
                "video": video,
                "lang": batch.lang[index],
                "phase_token_mask": batch.phase_token_mask[index],
                "retrieval_weight": batch.retrieval_weight[index],
                "video_id": batch.video_id[index],
            }
        )
    return examples


def vla_jepa_world_loss_from_flat_tokens(
    predicted_states: Tensor,
    target_states: Tensor,
    phase_token_mask: Tensor | None,
    *,
    target_temporal_steps: int,
    retrieval_weight: Tensor | None = None,
    empty_mask: Literal["error", "ignore"] = "error",
) -> tuple[Tensor, MaskedJEPALossOutput | None]:
    """Select the backward-compatible full or MetaTTT phase loss path.

    When no phase mask is supplied this calls the exact upstream
    ``F.l1_loss(..., reduction="mean")`` expression. Diagnostics are returned
    separately so training loops that sum a loss dictionary cannot accidentally
    optimize ``full_loss`` as a second objective.
    """

    if phase_token_mask is None:
        return F.l1_loss(predicted_states, target_states, reduction="mean"), None

    diagnostics = vla_jepa_phase_loss_from_flat_tokens(
        predicted_states,
        target_states,
        phase_token_mask,
        target_temporal_steps=target_temporal_steps,
        retrieval_weight=retrieval_weight,
        empty_mask=empty_mask,
    )
    return diagnostics.loss, diagnostics


def vla_jepa_phase_loss_from_flat_tokens(
    predicted_states: Tensor,
    target_states: Tensor,
    phase_token_mask: Tensor,
    *,
    target_temporal_steps: int,
    retrieval_weight: Tensor | None = None,
    empty_mask: Literal["error", "ignore"] = "error",
) -> MaskedJEPALossOutput:
    """Restore VLA-JEPA flat latent tokens and apply the MetaTTT phase loss.

    The upstream VLA-JEPA predictor currently emits ``[B, T*N, D]``.  It also
    knows the number of temporal target steps (normally encoded video steps minus
    one).  This adapter derives ``N``, restores ``[B, T, N, D]``, and delegates
    the scientifically important normalization and masking to the shared loss.

    ``phase_token_mask`` is defined over *target* temporal steps, not the context
    step that was removed when constructing the future-latent target.
    """

    if predicted_states.ndim != 3:
        raise ValueError("predicted_states must have shape [batch, flat_tokens, dim]")
    if target_states.shape != predicted_states.shape:
        raise ValueError("target_states must match predicted_states")
    if not isinstance(target_temporal_steps, int) or target_temporal_steps <= 0:
        raise ValueError("target_temporal_steps must be a positive integer")

    batch_size, flat_tokens, embed_dim = predicted_states.shape
    if flat_tokens % target_temporal_steps:
        raise ValueError(
            f"{flat_tokens} flat tokens cannot be divided into "
            f"{target_temporal_steps} temporal steps"
        )
    spatial_tokens = flat_tokens // target_temporal_steps
    expected_mask_shape = (batch_size, target_temporal_steps)
    if phase_token_mask.shape != expected_mask_shape:
        raise ValueError(
            f"phase_token_mask must have target-time shape {expected_mask_shape}, "
            f"got {tuple(phase_token_mask.shape)}"
        )

    prediction_4d = predicted_states.reshape(
        batch_size, target_temporal_steps, spatial_tokens, embed_dim
    )
    target_4d = target_states.reshape(
        batch_size, target_temporal_steps, spatial_tokens, embed_dim
    )
    return phase_masked_jepa_l1_loss(
        prediction_4d,
        target_4d,
        phase_token_mask,
        retrieval_weight=retrieval_weight,
        empty_mask=empty_mask,
    )
