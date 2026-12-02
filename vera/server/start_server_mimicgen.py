"""Build a MotionPolicyGripper policy for MimicGen (sim): a WAN planner and the MimicGen Jacobian IDM.

The default planner is mimicgen-wan-1.3b, trained on MimicGen video with the two views (agentview
and wrist, 128x128 each) side by side, 128x256. A planner trained on a wider canvas, such as the
cross-embodiment omni-wan (576 wide), gets the two views padded with black on the right; the policy
handles the pad. The IDM (the local checkpoint VERA_MIMICGEN_DYNAMICS_CKPT, or a W&B run given with
--dynamics-run-id) reads the same two views. Mirrors start_server_droid.build_policy but uses
MotionPolicyGripper (gripper gating).

The config enables grouped adaptive channel gains, which update from the realized motion that
an in-process runner reports through ``observe_rollout_feedback``. The websocket protocol has
no such report, so through this server the gains stay at 1.0 and served rollouts run without
them; an in-process MimicgenRunner with the same config adapts them.

    python -m vera.server.start_vera_server --embodiment mimicgen --port 8800 --vis-port 8801 --sample-steps 10
"""

import logging
import os
from pathlib import Path

import torch

from vera.policy.motion_policy_gripper import MotionPolicyGripper, MotionPolicyGripperCfg
from vera.policy.cartesian_policy_support import AdaptiveControllerCfg
from vera.server.builder_utils import (
    default_flow_planner_data_root,
    infer_debug_dump_model_name,
    load_wan_planner_config,
    local_or_wandb_dynamics_cfg,
    resolve_context_pixel_frames,
    resolve_sample_steps,
    wan_controller_cfg,
    wan_planner_cfg,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

_REPO_ROOT = Path(__file__).resolve().parents[2]

# ── WAN planner (the hosted mimicgen-wan-1.3b folder) ──
DEFAULT_WAN_ALGO_CONFIG_PATH = _REPO_ROOT / "vera-ckpts" / "mimicgen-wan-1.3b" / "algo_config.yaml"

# ── mimicgen Jacobian IDM (env-overridable to swap checkpoints/arch) ──
#   The loader (motion_policy_loading.load_checkpoint) is arch-agnostic: it reads the run's
#   model_cfg + dataset normalization, so swapping run/project is enough.
#   W&B is used only when a run id is given (--dynamics-run-id or VERA_DYNAMICS_RUN_ID) and the
#   local checkpoint below is missing.
DYNAMICS_ENTITY = os.environ.get("VERA_DYNAMICS_ENTITY", "your-wandb-entity")
DYNAMICS_PROJECT = os.environ.get("VERA_DYNAMICS_PROJECT", "jacobian-learning")
DEFAULT_DYNAMICS_RUN_ID = os.environ.get("VERA_DYNAMICS_RUN_ID")

# Local IDM checkpoint hook: VERA_MIMICGEN_DYNAMICS_CKPT points at a downloaded
# model.ckpt with a config.yaml sidecar next to it (the HF bundle layout). If the
# path exists we load it directly and skip wandb resolution entirely — needed on
# machines without wandb access. Default matches the release checkpoint layout.
DEFAULT_DYNAMICS_CKPT = os.environ.get(
    "VERA_MIMICGEN_DYNAMICS_CKPT",
    str(_REPO_ROOT / "vera-ckpts" / "idm-mimicgen-285ouq1q" / "model.ckpt"),
)

# ── mimicgen dualview ──
MIMICGEN_VIEW_KEYS = ["agentview_image", "robot0_eye_in_hand_image"]
DIFFUSION_SAMPLING_TIMESTEPS = 40
MOTION_PLAN_SCALE = 1.0


def build_policy(
    device: torch.device,
    algo_config_path: str | None = None,
    flow_planner_data_root: str | None = None,
    dynamics_run_id: str | None = DEFAULT_DYNAMICS_RUN_ID,
    text_conditioning: str | None = None,
    sample_steps_override: int | None = None,
    lang_guidance_override: float | None = None,
    hist_guidance_override: float | None = None,
    tracker_backend: str = "cotracker",   # see docs/MIMICGEN_REPRODUCTION.md#tracker
    control_view_keys: list[str] | None = None,
    **_ignored,
) -> MotionPolicyGripper:
    algo_config_path = algo_config_path or str(DEFAULT_WAN_ALGO_CONFIG_PATH)
    flow_planner_data_root = flow_planner_data_root or default_flow_planner_data_root(algo_config_path)
    view_keys = list(control_view_keys) if control_view_keys else MIMICGEN_VIEW_KEYS

    # --- env overrides for the mimicgen control params (no CLI plumbing) ---
    #  VERA_TRACKER_BACKEND   (overrides the build_policy arg; default cotracker)
    #  VERA_MOTION_PLAN_SCALE (default 1.0)
    #  VERA_N_ACTION_STEPS    (default 8; number of committed steps per planned chunk)
    tracker_backend = os.environ.get("VERA_TRACKER_BACKEND", tracker_backend)
    motion_plan_scale = float(os.environ.get("VERA_MOTION_PLAN_SCALE", MOTION_PLAN_SCALE))
    n_action_steps = int(os.environ.get("VERA_N_ACTION_STEPS", "8"))

    wan = load_wan_planner_config(algo_config_path)
    eff_steps, _ = resolve_sample_steps(wan, sample_steps_override, DIFFUSION_SAMPLING_TIMESTEPS)
    future_pixel_frames = wan.future_pixel_frames
    # context length MUST match the trained N: required_pixel_frames = 1 + (N-1)*stride, the
    # number of context frames the WAN was trained on (it decodes to N context latents under the
    # VAE stride). A shorter context, e.g. 9 instead of 21 frames for N=6, stride=4, degrades the
    # dream.
    context_pixel_frames, _ = resolve_context_pixel_frames(wan, max(wan.n_latent - 1, 0))

    logging.info(
        "MIMICGEN WAN budget: N=%d M=%d stride=%d ctx=%d future=%d steps=%d views=%s",
        wan.n_latent, wan.m_latent, wan.stride, context_pixel_frames, future_pixel_frames,
        eff_steps, view_keys,
    )
    logging.info("MIMICGEN control params: motion_plan_scale=%.2f n_action_steps=%d tracker=%s",
                 motion_plan_scale, n_action_steps, tracker_backend)

    planner_cfg = wan_planner_cfg(
        algo_config_path, eff_steps, flow_planner_data_root, tracker_backend,
    )
    # prefer a local checkpoint (env var / release layout) over wandb resolution
    dynamics_cfg = local_or_wandb_dynamics_cfg(
        DEFAULT_DYNAMICS_CKPT, DYNAMICS_ENTITY, DYNAMICS_PROJECT, dynamics_run_id,
        label="MIMICGEN", env_var="VERA_MIMICGEN_DYNAMICS_CKPT",
    )
    controller_cfg = wan_controller_cfg()
    cfg = MotionPolicyGripperCfg(
        name="motion_policy_gripper",
        motion_planner=planner_cfg,
        dynamics_model=dynamics_cfg,
        controller=controller_cfg,
        motion_plan_scale=motion_plan_scale,
        # action_chunk_horizon = the dream's future frames (M*stride=16, == the eval's task_horizon);
        # n_action_steps = exec_horizon (commit this many of the planned chunk per step).
        action_chunk_horizon=future_pixel_frames,
        n_action_steps=n_action_steps,
        context_frames=context_pixel_frames,
        control_view_keys=view_keys,
        debug_dump_model_name=infer_debug_dump_model_name(algo_config_path, wan.algorithm),
        gripper_command_mode="gated",
        gripper_thresh=0.18,
        gripper_close_thresh=0.18,
        gripper_open_thresh=0.18,
        gripper_deadband_thresh=0.12,
        gripper_min_hold_steps=15,  # longer hold debounces gripper-gate open/close chatter
        gripper_jacobian_focus_gain=-10.0,
        gripper_jacobian_focus_bottom_margin_ratio=0.08984375,
        gripper_realign_on_step0=True,
        gripper_fixed_value=None,
        action_scale_translation=0.12,
        action_scale_yaw=1.0 / 45.0,  # 0.0222
        # Served over the websocket these gains stay at 1.0 (see the module docstring).
        adaptive_controller=AdaptiveControllerCfg(
            enabled=True,
            mode="state_delta_grouped",
            ema_alpha=0.2,
            invalid_track_penalty=0.25,
            lam_max_scale=4.0,
            action_gain_min_scale=0.35,
            action_gain_max_scale=1.0,
            use_track_mismatch_for_lam=False,
            grouped_action_ema_alpha=0.18,
            grouped_action_step_up=0.08,
            grouped_action_step_down=0.18,
            translation_gain_min_scale=0.45,
            translation_gain_max_scale=1.2,
            rotation_gain_min_scale=0.45,
            rotation_gain_max_scale=1.2,
            gripper_gain_min_scale=0.85,
            gripper_gain_max_scale=1.2,
            enable_gripper_channel_adaptation=True,
        ),
    )
    return MotionPolicyGripper(cfg, device=device)
