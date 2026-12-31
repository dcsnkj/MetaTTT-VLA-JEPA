"""Thin adapters for supported world-action/VLA backbones."""

from metattt.backbones.vla_jepa import (
    phase_token_batch_to_vla_examples,
    resolve_video_cot_prompt,
    vla_jepa_phase_loss_from_flat_tokens,
    vla_jepa_world_loss_from_flat_tokens,
)

__all__ = [
    "phase_token_batch_to_vla_examples",
    "resolve_video_cot_prompt",
    "vla_jepa_phase_loss_from_flat_tokens",
    "vla_jepa_world_loss_from_flat_tokens",
]
