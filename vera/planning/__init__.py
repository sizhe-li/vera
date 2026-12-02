"""WAN video planning.

Import the modules explicitly; they pull the WAN stack (torch, einops, transformers):
  - vera.planning.wan_pipeline    : WanPipeline, GenerationConfig, VideoCondition,
                                    MotionTrackConfig
  - vera.planning.registry        : build_motion_planner
  - vera.models.wan.runtime_t2v   : WanTextToVideoRuntime (inference, no Lightning)
  - vera.models.wan.runtime_i2v   : WanImageToVideoRuntime
  - vera.models.wan.modules.model : WanModel (the DiT)

This __init__ stays import-light so ``import vera.planning`` works without the heavy deps.
"""
