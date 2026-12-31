"""Core, backbone-independent building blocks for MetaTTT.

The public schema symbols are loaded lazily so dependency-light utilities such
as runtime preflights can run without importing PyTorch.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = ["FailureContext", "PhaseTokenBatch", "RetrievedPhaseExperience"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("metattt.schemas"), name)
    globals()[name] = value
    return value
