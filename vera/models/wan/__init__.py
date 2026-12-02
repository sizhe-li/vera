"""WAN training tasks, imported on first attribute access."""
from vera.utils.lazy_exports import lazy_exports

_EXPORTS = {
    "WanDecoder": ("vera.training.tasks.wan.wan_decoder", "WanDecoder"),
    "WanImageToVideo": ("vera.training.tasks.wan.wan_i2v", "WanImageToVideo"),
    "WanTextToVideo": ("vera.training.tasks.wan.wan_t2v", "WanTextToVideo"),
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
