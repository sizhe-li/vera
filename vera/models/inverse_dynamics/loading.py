"""Construct inference dynamics directly from model configuration and weights."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from importlib import import_module
from typing import Any

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf

from vera.models.loading import adapt_state_dict_prefixes


_DIRECT_MODELS = {
    "pure_transformer_action": ("pure_transformer_action_model", "PureTransformerActionModel"),
}
_JACOBIAN_TASKS = {
    "image_jacobian", "latent_jacobian", "dino_chunk_jacobian",
    "dino_feature_jacobian", "dino_feature_jacobian_imageres",
}


class DynamicsModel(torch.nn.Module):
    """Inference container with the same ``model.*`` state keys as the training task."""

    def __init__(self, cfg: DictConfig, model: torch.nn.Module):
        super().__init__()
        self.cfg = cfg
        self.model = model
        self.dataset_metadata: dict[str, Any] = {}

    def set_dataset_metadata(self, metadata: dict[str, Any]) -> None:
        self.dataset_metadata = metadata or {}

    def _adapt_state_dict_for_compile(self, state_dict):
        return adapt_state_dict_prefixes(state_dict, target_keys=self.state_dict().keys())

    @property
    def device(self):
        return next(self.parameters(), torch.empty(0)).device

    @torch.no_grad()
    def sample_action(self, primary, secondary=None):
        return self.model(
            primary.to(self.device),
            None if secondary is None else secondary.to(self.device),
        )


def build_dynamics_model(algo_cfg) -> DynamicsModel | None:
    """Build supported Jacobian inference models without importing training tasks.

    Unsupported algorithm families return None so callers can choose their own
    explicit adapter. Model names/configuration validation stay in the model registry.
    """
    if is_dataclass(algo_cfg):
        cfg = OmegaConf.create(asdict(algo_cfg))
    elif isinstance(algo_cfg, DictConfig):
        cfg = OmegaConf.create(OmegaConf.to_container(algo_cfg, resolve=True))
    else:
        cfg = OmegaConf.create(algo_cfg)
    name = cfg.get("name")
    if name == "jacobian_vanilla":
        # Match the historical training-registry alias without importing training.
        name = cfg.name = "image_jacobian"
    if name not in _JACOBIAN_TASKS and name not in _DIRECT_MODELS:
        return None
    cfg.setdefault("robot_name", "")
    cfg.setdefault("compile", False)
    if name in _DIRECT_MODELS:
        module_name, class_name = _DIRECT_MODELS[name]
        module = import_module(f"vera.models.inverse_dynamics.direct.{module_name}")
        model_class = getattr(module, class_name)
        defaults = OmegaConf.create(asdict(getattr(module, class_name + "Cfg")()))
        cfg.model = OmegaConf.merge(defaults, cfg.get("model") or {})
        cfg.setdefault("image_size", [252, 252])
        image_size = cfg.image_size
        kwargs = OmegaConf.to_container(cfg.model, resolve=True)
        if len(image_size) != 2:
            raise ValueError(f"Expected image_size [H,W], got {image_size}")
        kwargs["image_size"] = tuple(int(size) for size in image_size)
        return DynamicsModel(cfg, model_class(**kwargs))

    from vera.models.inverse_dynamics.jacobian.registry import resolve_model_cfg, resolve_model_instance

    model_cfg_input = cfg.model
    if name in {"image_jacobian", "latent_jacobian"}:
        if name == "image_jacobian":
            torch.set_float32_matmul_precision("high")
        cfg.setdefault("image_size", [252, 252])
        model_cfg_input = OmegaConf.to_container(model_cfg_input, resolve=True)
        if "image_size" not in model_cfg_input and cfg.image_size is not None:
            image_size = cfg.image_size
            model_cfg_input["image_size"] = int(
                image_size[0] if isinstance(image_size, (list, tuple, ListConfig)) else image_size
            )
    model_cfg = resolve_model_cfg(model_cfg_input)
    model = resolve_model_instance(model_cfg)
    if name in {"image_jacobian", "latent_jacobian"}:
        model = torch.compile(model, disable=not cfg.compile)
    runtime = DynamicsModel(cfg, model)
    if name.startswith("dino_"):
        cfg.setdefault("image_size", [252, 252])
    if name == "dino_feature_jacobian":
        runtime.register_buffer("target_dim_std", torch.ones(int(model_cfg.spatial_dim)))
        cfg.setdefault("head_init_std", 0.01)
        if hasattr(model, "head") and cfg.head_init_std > 0:
            head = model.head
            linears = [m for m in head] if isinstance(head, torch.nn.Sequential) else [head]
            last_linear = next((m for m in reversed(linears) if isinstance(m, torch.nn.Linear)), None)
            if last_linear is not None:
                with torch.no_grad():
                    last_linear.weight.normal_(0.0, float(cfg.head_init_std))
                    if last_linear.bias is not None:
                        last_linear.bias.zero_()
    if name == "dino_feature_jacobian_imageres":
        cfg.setdefault("head_init_std", 0.01)
        if hasattr(model, "head") and cfg.head_init_std > 0:
            with torch.no_grad():
                for layer in model.head.modules():
                    if isinstance(layer, torch.nn.Conv2d) and layer.out_channels == model.command_dim * model.spatial_dim:
                        layer.weight.normal_(0.0, float(cfg.head_init_std))
                        if layer.bias is not None:
                            layer.bias.zero_()
    return runtime
