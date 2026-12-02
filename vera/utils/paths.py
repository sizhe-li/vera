"""Public-release path resolution.

vera's configs reference data/checkpoint roots via Hydra ``${oc.env:VERA_DATA_PREFIX,...}``
interpolation so a deployment overrides them with env vars instead of editing yaml. This
module exposes the same roots for *code* paths. The defaults are placeholders; set the env
vars for your environment.
"""
from __future__ import annotations
import json
import os
from pathlib import Path

DATA_PREFIX_ENV = "VERA_DATA_PREFIX"
SCRATCH_PREFIX_ENV = "VERA_SCRATCH_PREFIX"
# Prefix that the previous release used for the VERA_* settings read through getenv().
PREVIOUS_ENV_PREFIX = "OKTO_"


def getenv(name: str, default: str | None = None) -> str | None:
    """Read the ``VERA_*`` setting ``name``, or its previous-release name when only that is set."""
    value = os.environ.get(name)
    if value is None and name.startswith("VERA_"):
        value = os.environ.get(PREVIOUS_ENV_PREFIX + name[len("VERA_"):])
    return default if value is None else value


def data_prefix() -> str:
    """Root for shared datasets/checkpoints (override with $VERA_DATA_PREFIX)."""
    return os.environ.get(DATA_PREFIX_ENV, "/path/to/data")


def scratch_prefix() -> str:
    """Root for scratch data (override with $VERA_SCRATCH_PREFIX)."""
    return os.environ.get(SCRATCH_PREFIX_ENV, "/path/to")


def resolve(path: str) -> str:
    """Rewrite a path under the placeholder prefixes onto the configured prefixes."""
    return path.replace("/path/to/data", data_prefix()).replace(
        "/path/to", scratch_prefix()
    )


def repository_root() -> Path:
    """Return the directory containing this VERA package, independent of cwd."""
    return Path(__file__).resolve().parents[2]


def configuration_path(relative: str = "") -> Path:
    """Locate a packaged YAML or configuration directory without a source checkout."""
    root = Path(__file__).resolve().parents[1] / "configurations"
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Configuration path must be relative to {root}: {relative!r}")
    return candidate


def _settings_file() -> Path:
    configured = os.environ.get("VERA_PATHS_CONFIG")
    if configured:
        return Path(configured).expanduser().resolve()
    config_home = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return config_home.expanduser() / "vera" / "paths.json"


def _settings() -> tuple[Path, dict]:
    path = _settings_file()
    try:
        settings = json.loads(path.read_text())
    except FileNotFoundError:
        if os.environ.get("VERA_PATHS_CONFIG"):
            raise FileNotFoundError(f"VERA_PATHS_CONFIG does not exist: {path}") from None
        return path, {}
    if not isinstance(settings, dict):
        raise ValueError(f"VERA paths configuration must be a JSON object: {path}")
    return path, settings


def _configured_path(key: str, env: str, *, dependency: bool = False) -> Path | None:
    override = os.environ.get(env)
    if override:
        path = Path(override).expanduser()
        if not path.is_absolute():
            raise ValueError(f"{env} must be an absolute path: {override!r}")
        return path
    settings_path, settings = _settings()
    if dependency:
        settings = settings.get("dependencies", {})
        if not isinstance(settings, dict):
            raise ValueError(f"dependencies must be a JSON object: {settings_path}")
    value = settings.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a nonempty path string: {settings_path}")
    path = Path(value).expanduser()
    return path if path.is_absolute() else (settings_path.parent / path).resolve()


def dependency_root(name: str) -> Path | None:
    """Resolve an optional checkout from VERA_<NAME>_ROOT or machine settings.

    Machine settings live at $VERA_PATHS_CONFIG or $XDG_CONFIG_HOME/vera/paths.json.
    Use {"dependencies": {"alltracker": "/path/to/checkout"}}; relative paths in
    this JSON are relative to the settings file, not the current working directory.
    """
    if not name or not all(c.isalnum() or c == "_" for c in name):
        raise ValueError(f"Invalid dependency name: {name!r}")
    return _configured_path(name, f"VERA_{name.upper()}_ROOT", dependency=True)
