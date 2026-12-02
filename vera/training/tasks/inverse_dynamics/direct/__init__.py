"""Direct inverse-dynamics training tasks, imported on first attribute access."""
from vera.utils.lazy_exports import lazy_exports

_MODULE = "vera.training.tasks.inverse_dynamics.direct"
_EXPORTS = {
    "PureTransformerAction": (f"{_MODULE}.pure_transformer_action", "PureTransformerAction"),
    "PureTransformerActionCfg": (f"{_MODULE}.pure_transformer_action", "PureTransformerActionCfg"),
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
