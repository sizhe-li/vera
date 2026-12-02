"""Package attributes that are imported on first access."""
from __future__ import annotations

import sys
from importlib import import_module
from typing import Callable


def lazy_exports(
    package: str, exports: dict[str, tuple[str, str]]
) -> tuple[Callable[[str], object], Callable[[], list[str]]]:
    """Return the ``__getattr__`` and ``__dir__`` of a package with lazy exports.

    ``exports`` maps each exported name to ``(module, attribute)``. The module is imported the
    first time the name is read, and the value is then cached in the package namespace.
    """
    namespace = sys.modules[package].__dict__

    def __getattr__(name: str) -> object:
        if name not in exports:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        module, attribute = exports[name]
        value = getattr(import_module(module), attribute)
        namespace[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted(set(namespace) | set(exports))

    return __getattr__, __dir__
