"""Compatibility shim for LIBERO init-state pickles under torch>=2.6.

LIBERO ships its ``.pruned_init`` files as ``torch.load`` pickles that embed
plain numpy arrays. torch>=2.6 defaults ``weights_only=True`` and refuses those
globals. These files are read-only upstream benchmark assets, so the study
environment may safely load them with ``weights_only=False``. The shim only
changes the *default* for callers that do not pass the argument themselves, so
explicit call sites keep their own policy.
"""
from __future__ import annotations

import functools

import torch as _torch

_ORIGINAL_LOAD = _torch.load


@functools.wraps(_ORIGINAL_LOAD)
def _load_with_numpy_allowlist(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_LOAD(*args, **kwargs)


def allow_libero_init_state_load() -> None:
    """Allow LIBERO's numpy-encoded init-state pickles to load."""

    if getattr(_torch.load, "__name__", "") != "_load_with_numpy_allowlist":
        _torch.load = _load_with_numpy_allowlist