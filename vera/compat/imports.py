"""Resolve historical import paths to the same canonical module objects.

The finder does no model imports at installation. This keeps old checkpoint
class references loadable without executing duplicate module registrations.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys

from ._module_map import MODULE_PREFIXES, OKTO_PREFIXES


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str):
        self.target = target

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        # Import into its canonical name first. Returning the canonical object
        # from create_module would overwrite its __spec__ with the alias spec.
        sys.modules[module.__name__] = importlib.import_module(self.target)


class _LegacyFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.include_okto = False
        self.prefixes = sorted(MODULE_PREFIXES, key=len, reverse=True)

    def target_for(self, fullname: str) -> str | None:
        original = fullname
        if self.include_okto:
            if fullname == 'okto':
                return 'vera'
            for old, new in OKTO_PREFIXES.items():
                if fullname == old or fullname.startswith(old + '.'):
                    fullname = new + fullname[len(old):]
                    break
        for old in self.prefixes:
            if fullname == old or fullname.startswith(old + '.'):
                return MODULE_PREFIXES[old] + fullname[len(old):]
        return fullname if fullname != original else None

    def find_spec(self, fullname, path=None, target=None):
        canonical = self.target_for(fullname)
        if canonical is None:
            return None
        spec = importlib.util.find_spec(canonical)
        if spec is None:
            return None
        return importlib.util.spec_from_loader(
            fullname, _AliasLoader(canonical),
            is_package=spec.submodule_search_locations is not None,
        )


def install_legacy_imports(*, include_okto: bool = False) -> None:
    """Install VERA aliases; OKTO aliases are explicitly opt-in for old pickles."""
    for finder in sys.meta_path:
        if isinstance(finder, _LegacyFinder):
            finder.include_okto |= include_okto
            return
    finder = _LegacyFinder()
    finder.include_okto = include_okto
    sys.meta_path.insert(0, finder)
