"""Loss functions used by MetaTTT adaptation."""

from metattt.losses.masked_jepa_loss import (
    MaskedJEPALossOutput,
    phase_masked_jepa_l1_loss,
)

__all__ = ["MaskedJEPALossOutput", "phase_masked_jepa_l1_loss"]
