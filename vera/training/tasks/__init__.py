"""Training tasks, imported on first attribute access."""
from vera.utils.lazy_exports import lazy_exports

_EXPORTS = {
    "PureTransformerAction": (
        "vera.training.tasks.inverse_dynamics.direct.pure_transformer_action",
        "PureTransformerAction",
    ),
    "PureTransformerActionCfg": (
        "vera.training.tasks.inverse_dynamics.direct.pure_transformer_action",
        "PureTransformerActionCfg",
    ),
    "ImageJacobian": (
        "vera.training.tasks.inverse_dynamics.jacobian.image_jacobian",
        "ImageJacobian",
    ),
    "ImageJacobianCfg": (
        "vera.training.tasks.inverse_dynamics.jacobian.image_jacobian",
        "ImageJacobianCfg",
    ),
    "LatentJacobian": (
        "vera.training.tasks.inverse_dynamics.jacobian.latent_jacobian",
        "LatentJacobian",
    ),
    "LatentJacobianCfg": (
        "vera.training.tasks.inverse_dynamics.jacobian.latent_jacobian",
        "LatentJacobianCfg",
    ),
    "DinoFeatureJacobian": (
        "vera.training.tasks.inverse_dynamics.jacobian.dino_feature_jacobian",
        "DinoFeatureJacobian",
    ),
    "DinoFeatureJacobianCfg": (
        "vera.training.tasks.inverse_dynamics.jacobian.dino_feature_jacobian",
        "DinoFeatureJacobianCfg",
    ),
    "DinoChunkJacobian": (
        "vera.training.tasks.inverse_dynamics.jacobian.dino_chunk_jacobian",
        "DinoChunkJacobian",
    ),
    "DinoChunkJacobianCfg": (
        "vera.training.tasks.inverse_dynamics.jacobian.dino_chunk_jacobian",
        "DinoChunkJacobianCfg",
    ),
    "DinoFeatureJacobianImageRes": (
        "vera.training.tasks.inverse_dynamics.jacobian.dino_feature_jacobian_imageres",
        "DinoFeatureJacobianImageRes",
    ),
    "DinoFeatureJacobianImageResCfg": (
        "vera.training.tasks.inverse_dynamics.jacobian.dino_feature_jacobian_imageres",
        "DinoFeatureJacobianImageResCfg",
    ),
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
