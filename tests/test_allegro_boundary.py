"""vera/ imports no module of the Allegro-Sim environment package.

The environment package in allegro_env/ is installed on its own, and the Allegro runner loads it
by the module names in its settings when a runner is built. ENV_PACKAGE_MODULES lists the
package's top-level modules.

An import counts whether it is an import statement or a module name written in a call of
importlib.import_module or __import__. This is a static scan; it imports none of the named
packages.
"""
import ast
from pathlib import Path

import pytest

import vera

VERA_DIR = Path(vera.__file__).parent
ROOT = VERA_DIR.parent

ENV_PACKAGE_MODULES = ("neural_jacobian_release", "crm", "scenarios", "quasistatic_simulator")


def _imported_modules(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.lineno, node.module
        elif (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", getattr(node.func, "id", None))
            in {"import_module", "__import__"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            yield node.lineno, node.args[0].value


def _is_forbidden(module: str, names) -> bool:
    return any(module == name or module.startswith(name + ".") for name in names)


def _vera_imports_of(names) -> list[str]:
    files = sorted(VERA_DIR.rglob("*.py"))
    assert files, f"no Python files under {VERA_DIR}"
    return [
        f"{py.relative_to(ROOT)}:{line}: {module}"
        for py in files
        for line, module in _imported_modules(py)
        if _is_forbidden(module, names)
    ]


@pytest.mark.parametrize("name", ENV_PACKAGE_MODULES)
def test_scan_finds_imports_of_the_environment_package(tmp_path, name):
    path = tmp_path / "example.py"
    path.write_text(
        f"import {name}\n"
        f"import {name}x\n"
        "def load():\n"
        f"    from {name}.sub import thing\n"
        f"    return __import__('{name}.sub')\n"
        f"NAME = '{name}.sub'\n"
    )
    found = [(line, module) for line, module in _imported_modules(path) if _is_forbidden(module, ENV_PACKAGE_MODULES)]
    assert sorted(found) == [(1, name), (4, f"{name}.sub"), (5, f"{name}.sub")]


def test_the_environment_package_has_these_modules():
    package = ROOT / "allegro_env"
    if not package.is_dir():
        pytest.skip("allegro_env/ is not next to vera/")
    modules = sorted(path.parent.name for path in package.glob("*/__init__.py"))
    assert modules == sorted(ENV_PACKAGE_MODULES)


def test_vera_imports_no_environment_package_module():
    hits = _vera_imports_of(ENV_PACKAGE_MODULES)
    assert not hits, "\n".join(hits)

