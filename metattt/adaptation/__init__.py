"""Safe LoRA test-time adaptation primitives."""

from metattt.adaptation.engine import AdaptationOutcome, PhaseTTTAdapter
from metattt.adaptation.distributed import (
    PreparedVLAJEPATTTRuntime,
    prepare_vla_jepa_ttt_runtime,
)
from metattt.adaptation.lora import (
    DEFAULT_FORBIDDEN_MODULE_PATTERNS,
    LoRAAdapterManager,
    LoRALinear,
    inject_lora_adapters,
)
from metattt.adaptation.optimizer import (
    NonFiniteAdaptationError,
    TTTOptimizerConfig,
    TTTStepBackend,
    TTTStepMetrics,
    TTTStepSummary,
    TorchTTTStepBackend,
    build_ttt_optimizer,
    run_ttt_steps,
)
from metattt.adaptation.phase_split import (
    PhaseMaskSplit,
    PhaseSplitConfig,
    build_nonphase_token_mask,
    split_phase_token_mask,
)
from metattt.adaptation.runtime import (
    VLAJEPATTTRuntime,
    build_vla_jepa_ttt_runtime,
    rebind_vla_jepa_ttt_optimizer,
)
from metattt.adaptation.state import AdapterStateManager
from metattt.adaptation.validator import (
    ValidationConfig,
    ValidationDecision,
    evaluate_adaptation,
    require_disjoint_token_masks,
)
from metattt.adaptation.vla_jepa_session import (
    VLAJEPAHeldOutVideoAdaptationResult,
    VLAJEPAPhaseAdaptationResult,
    adapt_vla_jepa_condition_batches,
    adapt_vla_jepa_phase_batch,
)

__all__ = [
    "AdaptationOutcome",
    "AdapterStateManager",
    "DEFAULT_FORBIDDEN_MODULE_PATTERNS",
    "LoRAAdapterManager",
    "LoRALinear",
    "NonFiniteAdaptationError",
    "PhaseMaskSplit",
    "PhaseSplitConfig",
    "PhaseTTTAdapter",
    "PreparedVLAJEPATTTRuntime",
    "TTTOptimizerConfig",
    "TTTStepBackend",
    "TTTStepMetrics",
    "TTTStepSummary",
    "TorchTTTStepBackend",
    "ValidationConfig",
    "ValidationDecision",
    "VLAJEPATTTRuntime",
    "VLAJEPAHeldOutVideoAdaptationResult",
    "VLAJEPAPhaseAdaptationResult",
    "adapt_vla_jepa_condition_batches",
    "adapt_vla_jepa_phase_batch",
    "build_nonphase_token_mask",
    "build_ttt_optimizer",
    "build_vla_jepa_ttt_runtime",
    "evaluate_adaptation",
    "inject_lora_adapters",
    "prepare_vla_jepa_ttt_runtime",
    "rebind_vla_jepa_ttt_optimizer",
    "require_disjoint_token_masks",
    "run_ttt_steps",
    "split_phase_token_mask",
]
