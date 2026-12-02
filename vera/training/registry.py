"""Training task registry.

Builtin tasks are declared by module and imported on first lookup, so a task
family whose optional dependencies are missing does not block the others. The
task modules do not register themselves; BUILTINS below is the only list.
"""
from vera.utils.registry import Registry

# Backward compatibility: old checkpoint configs may use "jacobian_vanilla".
ALGO_REGISTRY = Registry(
    "algorithm",
    name_aliases={"jacobian_vanilla": "image_jacobian"},
)

_DFOT = "vera.training.tasks.dfot"
_DIRECT = "vera.training.tasks.inverse_dynamics.direct"
_JACOBIAN = "vera.training.tasks.inverse_dynamics.jacobian"
_WAN = "vera.training.tasks.wan"

BUILTINS = {
    "dfot_motion_policy_joint": (f"{_DFOT}.dfot_motion_policy_joint", "DFoTMotionPolicyJoint", None),
    "pure_transformer_action": (
        f"{_DIRECT}.pure_transformer_action", "PureTransformerAction", "PureTransformerActionCfg"
    ),
    "image_jacobian": (f"{_JACOBIAN}.image_jacobian", "ImageJacobian", "ImageJacobianCfg"),
    "latent_jacobian": (f"{_JACOBIAN}.latent_jacobian", "LatentJacobian", "LatentJacobianCfg"),
    "dino_feature_jacobian": (
        f"{_JACOBIAN}.dino_feature_jacobian", "DinoFeatureJacobian", "DinoFeatureJacobianCfg"
    ),
    "dino_chunk_jacobian": (f"{_JACOBIAN}.dino_chunk_jacobian", "DinoChunkJacobian", "DinoChunkJacobianCfg"),
    "dino_feature_jacobian_imageres": (
        f"{_JACOBIAN}.dino_feature_jacobian_imageres",
        "DinoFeatureJacobianImageRes",
        "DinoFeatureJacobianImageResCfg",
    ),
    "wan_t2v": (f"{_WAN}.wan_t2v", "WanTextToVideo", None),
    "wan_i2v": (f"{_WAN}.wan_i2v", "WanImageToVideo", None),
    "wan_decoder": (f"{_WAN}.wan_decoder", "WanDecoder", None),
}
for _name, _spec in BUILTINS.items():
    ALGO_REGISTRY.declare(_name, *_spec)

register_algorithm = ALGO_REGISTRY.register
resolve_algorithm_cfg = ALGO_REGISTRY.resolve_cfg
resolve_algorithm_instance = ALGO_REGISTRY.build
list_algorithms = ALGO_REGISTRY.list
