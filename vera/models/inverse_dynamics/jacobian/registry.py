"""Registry of the Jacobian IDM model classes."""
from __future__ import annotations

from vera.utils.registry import Registry

from vera.models.inverse_dynamics.jacobian.base import BaseModelCfg, JacobianFieldInterface

# -----------------------------------------------------------------------------
# Global registry
# -----------------------------------------------------------------------------
MODEL_REGISTRY = Registry[JacobianFieldInterface, BaseModelCfg]("model")

# Builtin networks are declared by module and imported on first lookup, so
# building one model does not import the others or any training task.
_FIELDS = "vera.models.inverse_dynamics.jacobian"
BUILTINS = {
    "dpt": (f"{_FIELDS}.dpt_jacobian_field", "DptJacobianField", "DptJacobianFieldCfg"),
    "dpt_v2": (f"{_FIELDS}.dpt_v2_jacobian_field", "DptV2JacobianField", "DptV2JacobianFieldCfg"),
    "dpt_vggt_fusion": (
        f"{_FIELDS}.dpt_vggt_fusion_jacobian_field",
        "DptVggtFusionJacobianField",
        "DptVggtFusionJacobianFieldCfg",
    ),
    "vggt_jacobian": (f"{_FIELDS}.vggt_jacobian_field", "VggtJacobianField", "VggtJacobianFieldCfg"),
    "latent_dpt": (f"{_FIELDS}.latent_jacobian_field", "LatentJacobianField", "LatentJacobianFieldCfg"),
    "pure_transformer_jacobian": (
        f"{_FIELDS}.pure_transformer_jacobian_field",
        "PureTransformerJacobianField",
        "PureTransformerJacobianFieldCfg",
    ),
    "pure_transformer_jacobian_dino": (
        f"{_FIELDS}.pure_transformer_jacobian_dino_field",
        "PureTransformerJacobianDinoField",
        "PureTransformerJacobianDinoFieldCfg",
    ),
    "pure_transformer_jacobian_dino_vggt": (
        f"{_FIELDS}.pure_transformer_jacobian_dino_vggt_field",
        "PureTransformerJacobianDinoVggtField",
        "PureTransformerJacobianDinoVggtFieldCfg",
    ),
    "dino_feature_jacobian": (
        f"{_FIELDS}.dino_feature_jacobian_field",
        "DinoFeatureJacobianField",
        "DinoFeatureJacobianFieldCfg",
    ),
    "dino_chunk_jacobian": (
        f"{_FIELDS}.dino_chunk_jacobian_field",
        "DinoChunkJacobianField",
        "DinoChunkJacobianFieldCfg",
    ),
    "transformer": (
        f"{_FIELDS}.transformer_jacobian_field", "TransformerJacobianField", "TransformerJacobianFieldCfg"
    ),
    "unet": (f"{_FIELDS}.unet_jacobian_field", "UnetJacobianField", "UnetJacobianFieldCfg"),
}
for _name, _spec in BUILTINS.items():
    MODEL_REGISTRY.declare(_name, *_spec)

# -----------------------------------------------------------------------------
# Public API (stable surface)
# -----------------------------------------------------------------------------
register_model = MODEL_REGISTRY.register
resolve_model_cfg = MODEL_REGISTRY.resolve_cfg
resolve_model_instance = MODEL_REGISTRY.build
list_models = MODEL_REGISTRY.list
