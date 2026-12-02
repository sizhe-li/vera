"""Historical module prefixes mapped to canonical locations.

The longest matching prefix wins, so the order of the entries does not matter.
"""
MODULE_PREFIXES = {
    # vera.idm (Jacobian and direct IDMs, DFoT, shared training code)
    "vera.idm": "vera.training.tasks",
    "vera.idm.common": "vera.training.common",
    "vera.idm.common.base_pytorch_algo": "vera.training.base",
    "vera.idm.common.dino_tokenizer_transformer": "vera.models.components.backbones.dino_tokenizer_transformer",
    "vera.idm.common.dpt_config": "vera.models.components.backbones.dpt_config",
    "vera.idm.common.pure_transformer": "vera.models.components.backbones.pure_transformer",
    "vera.idm.dfot": "vera.models.dfot",
    "vera.idm.dfot.dfot_motion_policy_joint": "vera.training.tasks.dfot.dfot_motion_policy_joint",
    "vera.idm.dfot.diffusion.noise_schedule": "vera.models.components.diffusion.noise_schedule",
    "vera.idm.inverse_dynamics": "vera.training.tasks.inverse_dynamics.direct",
    "vera.idm.inverse_dynamics.models": "vera.models.inverse_dynamics.direct",
    "vera.idm.jacobian": "vera.training.tasks.inverse_dynamics.jacobian",
    "vera.idm.jacobian.backbones": "vera.models.inverse_dynamics.jacobian.backbones",
    "vera.idm.jacobian.backbones.dpt": "vera.models.components.backbones.dpt",
    "vera.idm.jacobian.models": "vera.models.inverse_dynamics.jacobian",
    "vera.idm.registry": "vera.training.registry",
    "vera.idm.wan": "vera.models.wan",
    # vera.video_model (WAN, planning)
    "vera.video_model": "vera.planning",
    "vera.video_model.algorithms": "vera.models",
    "vera.video_model.algorithms.common": "vera.training.tasks.wan",
    "vera.video_model.algorithms.common.base_pytorch_algo": "vera.training.tasks.wan.base",
    "vera.video_model.algorithms.wan": "vera.models.wan",
    "vera.video_model.algorithms.wan.utils.vis_utils": "vera.training.tasks.wan.flow_panels",
    "vera.video_model.algorithms.wan.wan_decoder": "vera.training.tasks.wan.wan_decoder",
    "vera.video_model.algorithms.wan.wan_i2v": "vera.training.tasks.wan.wan_i2v",
    "vera.video_model.algorithms.wan.wan_t2v": "vera.training.tasks.wan.wan_t2v",
    "vera.video_model.link": "vera.planning",
    "vera.video_model.utils": "vera.utils",
    # vera.experiments
    "vera.experiments": "vera.training.experiments",
    "vera.experiments.data_modules": "vera.training.data_modules",
    # vera.controller
    "vera.controller.nora_camera_reader": "vera.controller.droid_camera_reader",
    # vera.policy
    "vera.policy.motion_planner_registry": "vera.planning.registry",
    "vera.policy.world_models": "vera.tracking",
    # vera.utils
    "vera.utils.alltracker": "vera.tracking.visualization",
    "vera.utils.alltracker_utils": "vera.tracking.track_drawing",
    "vera.utils.drake_scenario_utils": "vera.env_runner.drake_scenario_utils",
    "vera.utils.droid_packed_format": "vera.datasets.core.flow_codec",
    "vera.utils.mimicgen_playback_utils": "vera.env_runner.mimicgen_playback_utils",
    # Modules of the previous release that live with the training tasks
    "vera.models.wan.utils.vis_utils": "vera.training.tasks.wan.flow_panels",
    "vera.training.backends": "vera.training.tasks",
    "vera.utils.video": "vera.utils",
    "vera.training.backends.wan.base_pytorch_algo": "vera.training.tasks.wan.base",
    "vera.training.callbacks": "vera.training",
    "vera.training.diagnostics.tensor_formatting": "vera.training.tensor_formatting",
}

# Opt-in prefixes for class paths pickled under the codebase's earlier package
# name (see vera.enable_legacy_ckpt_loading). They are rewritten first and the
# result is then looked up in MODULE_PREFIXES.
OKTO_PREFIXES = {
    "okto.algorithms": "vera.idm",
    "okto.policy": "vera.policy",
    "okto.utils": "vera.utils",
    "okto.datasets": "vera.datasets",
    "okto.experiments": "vera.experiments",
    "okto.server": "vera.server",
    "okto.env_runner": "vera.env_runner",
}
