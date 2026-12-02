from dataclasses import dataclass, field
from typing import Literal

from vera.controller.jacobian import ControllerCfg, JacobianController, tikhonov_solve  # noqa: F401

from .base_policy import BasePolicyCfg
from .cartesian_policy_support import AdaptiveControllerCfg


@dataclass
class ModelCheckpoint:
    entity: str
    project: str
    run_id: str
    option: Literal["latest", "best"] = "latest"
    force_redownload: bool = False


@dataclass
class PlannerCfg:
    ckpt: ModelCheckpoint | None = None
    ckpt_path: str | None = None
    algorithm_config_path: str | None = None
    diffusion_sampling_timesteps: int = 100
    flow_decoder_ckpt: ModelCheckpoint | None = None
    flow_decoder_ckpt_path: str | None = None
    flow_planner_data_root: str | None = None
    tracker_backend: Literal["alltracker", "cotracker", "megaflow"] = "alltracker"
    tracker_enabled: bool = True
    tracker_return_visualization: bool = True
    cotracker_model_name: str = "cotracker3_offline"
    cotracker_grid_size: int = 15
    alltracker_enabled: bool = True
    alltracker_return_visualization: bool = True
    alltracker_chunk_size: int | None = None
    alltracker_rate: int = 2
    alltracker_query_frame: int = 0
    alltracker_inference_iters: int = 4
    alltracker_conf_thr: float = 0.60
    alltracker_bkg_opacity: float = 0.0
    alltracker_temporal_stride: int = 1
    megaflow_model_name: str = "megaflow-track"
    megaflow_num_reg_refine: int = 8
    megaflow_query_frame: int = 0
    megaflow_rate: int = 4
    megaflow_autocast_dtype: str = "bfloat16"
    megaflow_vis_from_flow_mag: bool = False
    megaflow_vis_flow_mag_thresh: float = 96.0
    megaflow_bkg_opacity: float = 0.0


@dataclass
class DynamicsCfg:
    ckpt: ModelCheckpoint | None = None
    ckpt_path: str | None = None


@dataclass
class MotionPolicyCfg(BasePolicyCfg):
    name: Literal["motion_policy"]
    motion_planner: PlannerCfg
    dynamics_model: DynamicsCfg
    controller: ControllerCfg
    adaptive_controller: AdaptiveControllerCfg = field(
        default_factory=AdaptiveControllerCfg
    )
    motion_plan_scale: float = 1.0
    action_chunk_horizon: int = 16
    n_action_steps: int = 8
    context_frames: int | None = None
    control_view_keys: list[str] | None = None
    max_track_abs_dx: float | None = None
    max_track_disp_norm: float | None = None
    vis_track_sparsity: int = 100
    vis_track_sparsity_joint: int = 50
    jacobian_vis_abs_threshold: float = 0.0
    debug_dump_enabled: bool = False
    debug_dump_dir: str | None = None
    debug_dump_model_name: str | None = None
    debug_dump_task_name: str | None = None
    debug_dump_max_chunks: int = 200
    debug_dump_max_bytes: int = 5 * 1024**3
    debug_dump_min_free_bytes: int = 2 * 1024**3
    text_conditioning: str | list[str] | None = None
    normalization_compatibility_mode: Literal["off", "warn", "error"] = "warn"
    verbose: bool = True
    # Return raw per-step tensors (Jacobian, planned flow, tracks) in the step info
    # as "raw_artifacts".
    save_artifacts: bool = False
