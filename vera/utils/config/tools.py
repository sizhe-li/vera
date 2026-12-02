from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Type, TypeVar, Union

from dacite import Config, from_dict
from omegaconf import DictConfig, OmegaConf


T = TypeVar("T")


def get_typed_config(
    data_class: Type[T],
    cfg: Union[DictConfig, dict[str, Any]],
    extra_type_hooks: Optional[dict] = None,
) -> T:
    """
    Convert an OmegaConf DictConfig or plain dict into a strongly typed dataclass.

    Supports auto-conversion of common field types like Path and tuple.
    """
    # Convert dict -> DictConfig if necessary
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)

    # Convert to plain dict
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    # Base type hooks
    base_hooks = {
        Path: Path,  # convert str -> Path
        tuple: lambda v: tuple(v) if isinstance(v, list) else v,
    }

    # Merge hooks (user-specified overrides take precedence)
    hooks = {**base_hooks, **(extra_type_hooks or {})}

    return from_dict(
        data_class=data_class, data=cfg_dict, config=Config(type_hooks=hooks)
    )
