"""Framework factory utilities (auto-import resilient)."""

import importlib
import logging
import pkgutil

from starVLA.model.tools import FRAMEWORK_REGISTRY

try:
    from starVLA.training.trainer_utils import initialize_overwatch

    logger = initialize_overwatch(__name__)
except Exception:  # pragma: no cover - defensive fallback
    logger = logging.getLogger(__name__)

_log = getattr(logger, "log", None)
_log_warning = getattr(logger, "warning", None)


def _warn(message):
    if callable(_log_warning):
        _log_warning(message)
    elif callable(_log):
        _log(message)
    else:
        logging.getLogger(__name__).warning(message)


try:
    pkg_path = __path__
except NameError:
    pkg_path = None

if pkg_path is not None:
    try:
        for _, module_name, _ in pkgutil.iter_modules(pkg_path):
            importlib.import_module(f"{__name__}.{module_name}")
    except Exception as e:
        _warn(f"Failed to auto-import framework submodules: {e}")


def build_framework(cfg):
    if not hasattr(cfg.framework, "name"):
        cfg.framework.name = cfg.framework.framework_py
    if cfg.framework.name == "QwenOFT":
        from starVLA.model.framework.QwenOFT import Qwenvl_OFT

        return Qwenvl_OFT(cfg)
    if cfg.framework.name == "QwenFast":
        from starVLA.model.framework.QwenFast import Qwenvl_Fast

        return Qwenvl_Fast(cfg)
    framework_id = cfg.framework.name
    if framework_id not in FRAMEWORK_REGISTRY._registry:
        raise NotImplementedError(
            f"Framework {cfg.framework.name} is not implemented. Plz, python yourframework_py to specify framework module."
        )
    MODLE_CLASS = FRAMEWORK_REGISTRY[framework_id]
    return MODLE_CLASS(cfg)


__all__ = ["build_framework", "FRAMEWORK_REGISTRY"]