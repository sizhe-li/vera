"""
Hydra / OmegaConf config loading for the release.

Vendored, self-contained replacement for ``crm.common.load_hydra_cfg`` +
``crm.pipeline.resolvers.register_resolvers``. Only the resolvers the released
env configs use are registered: ``path``, ``path_join``, ``eval``,
``distribution_type``, and the third-party ``hya.*`` array resolvers.
"""

from enum import Enum
from pathlib import Path

import hya
import hydra
from omegaconf import DictConfig, OmegaConf

from neural_jacobian_release.common.paths import (
    NEURAL_JACOBIAN_DIR,
    Q_SYS_DIR,
    SCENARIOS_DIR,
)


class DistributionType(str, Enum):
    """Supported reset-sampling distributions."""

    POINT = "POINT"
    UNIFORM = "UNIFORM"
    NORMAL = "NORMAL"
    CONDITIONAL_UNIFORM = "CONDITIONAL_UNIFORM"


_PATHS = {
    "neural_jacobian": NEURAL_JACOBIAN_DIR,
    "neural_jacobian_scenarios": SCENARIOS_DIR,
    "neural_jacobian_q_sys": Q_SYS_DIR,
}


def _get_path(path: str) -> Path:
    if path not in _PATHS:
        raise ValueError(f"Unknown path name: {path!r}")
    return _PATHS[path]


def _path_join(a: str, b: str) -> str:
    return str(Path(a) / b)


def _get_distribution_type(name: str) -> DistributionType:
    return DistributionType[name]


def register_resolvers() -> None:
    """Register the OmegaConf resolvers used by the released env configs."""
    hya.get_default_registry().register_resolvers()

    resolvers = {
        "path": _get_path,
        "path_join": _path_join,
        "eval": eval,
        "distribution_type": _get_distribution_type,
    }
    for name, resolver in resolvers.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, resolver)


def load_hydra_cfg(path: Path) -> DictConfig:
    """
    Load a single-file hydra config. Call :func:`register_resolvers` first.
    """
    config_dir = str(path.parent)
    config_name = str(path.stem)
    with hydra.initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = hydra.compose(config_name=config_name)
    return cfg
