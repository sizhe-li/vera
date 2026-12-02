"""Jacobian field networks, imported on first attribute access.

The package exports each network declared in ``registry.BUILTINS`` and its config class.
"""
from vera.models.inverse_dynamics.jacobian.registry import BUILTINS as _BUILTINS
from vera.utils.lazy_exports import lazy_exports

_EXPORTS = {}
for _module, _network, _config in _BUILTINS.values():
    _EXPORTS[_network] = (_module, _network)
    _EXPORTS[_config] = (_module, _config)

__all__ = list(_EXPORTS)
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
