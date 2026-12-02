"""Build a MotionPolicyDroidNative policy for FR3 + DROID.

The policy solves with a denormalized Jacobian, so it emits du in physical
units and advertises actions_already_metric=True on the websocket handshake;
clients must not apply action_abs_scale again.

Supports both SE3-delta (dim_u=7) and joint-delta (dim_u=8) dynamics
checkpoints — action_mode is auto-discovered from checkpoint metadata.

Usage (this module only builds the policy; start_vera_server serves it):
    # SE3-delta default (dim_u=7)
    python -m vera.server.start_vera_server --embodiment droid --port 8800 \
        --algo-config ./vera-ckpts/wan-droid-14b/algo_config.yaml

    # an IDM from a W&B run, used only when no local IDM checkpoint
    # (VERA_DROID_DYNAMICS_CKPT) exists
    ... --dynamics-run-id <run id>

    # With text conditioning and the live viewer
    ... --text "pick up the red block" --vis-port 8766

The robot side connects with vera.controller (python -m vera.controller.run_controller
--backend robot), directly or through an SSH tunnel to the GPU machine:
    ssh -N -L 8800:localhost:8800 user@gpu-cluster
"""

import logging
import os
from pathlib import Path

import torch

from vera.policy.motion_policy_droid_native import (
    MotionPolicyDroidNative,
    MotionPolicyDroidNativeCfg,
)
from vera.server.builder_utils import (
    apply_guidance_overrides,
    check_context_pixel_frames,
    default_flow_planner_data_root,
    infer_debug_dump_model_name,
    load_wan_planner_config,
    local_or_wandb_dynamics_cfg,
    resolve_context_pixel_frames,
    resolve_sample_steps,
    wan_controller_cfg,
    wan_planner_cfg,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

# ── WAN planner (the hosted wan-droid-14b folder) ──────────────────
DEFAULT_WAN_ALGO_CONFIG_PATH = _REPO_ROOT / "vera-ckpts" / "wan-droid-14b" / "algo_config.yaml"

# ── Dynamics (Jacobian) checkpoints ──────────────────────────────────
# W&B is used only when --dynamics-run-id is given and the local checkpoint below is missing.
DYNAMICS_ENTITY = "your-wandb-entity"
DYNAMICS_PROJECT = "jacobian-learning"
DEFAULT_DYNAMICS_RUN_ID = None

# Local IDM checkpoint hook (mirrors start_server_mimicgen): VERA_DROID_DYNAMICS_CKPT
# points at a downloaded model.ckpt with a config.yaml sidecar next to it — exactly
# the hosted idm-droid/ bundle layout. If the path exists we load it directly and
# skip wandb resolution entirely (needed on machines without wandb access).
DEFAULT_DYNAMICS_CKPT = os.environ.get(
    "VERA_DROID_DYNAMICS_CKPT",
    str(_REPO_ROOT / "vera-ckpts" / "idm-droid" / "model.ckpt"),
)

# ── Runtime defaults ────────────────────────────────────────────────
DIFFUSION_SAMPLING_TIMESTEPS = 40
MOTION_PLAN_SCALE = 3.0  # multiplies the planned track displacements before the solve

# ── DROID camera views ──────────────────────────────────────────────
DROID_VIEW_KEYS = ["varied_1", "varied_2", "hand"]


def build_policy(
    device: torch.device,
    algo_config_path: str | None = None,
    flow_planner_data_root: str | None = None,
    dynamics_run_id: str | None = DEFAULT_DYNAMICS_RUN_ID,
    text_conditioning: str | None = None,
    sample_steps_override: int | None = None,
    lang_guidance_override: float | None = None,
    hist_guidance_override: float | None = None,
    tracker_backend: str = "alltracker",
    megaflow_model_name: str = "megaflow-track",
    megaflow_num_reg_refine: int = 8,
    cotracker_grid_size: int = 15,
) -> MotionPolicyDroidNative:
    algo_config_path = algo_config_path or str(DEFAULT_WAN_ALGO_CONFIG_PATH)
    flow_planner_data_root = flow_planner_data_root or default_flow_planner_data_root(
        algo_config_path
    )

    wan = load_wan_planner_config(algo_config_path)

    # ── Resolve runtime knobs: CLI override > yaml value > sane fallback ──
    # sample_steps falls back to 40 if a recipe yaml lacks the field.
    # lang/hist default to 0 (CFG disabled) if absent.
    eff_sample_steps, yaml_sample_steps = resolve_sample_steps(
        wan, sample_steps_override, DIFFUSION_SAMPLING_TIMESTEPS
    )
    guidance = apply_guidance_overrides(
        wan, algo_config_path, lang_guidance_override, hist_guidance_override
    )
    algo_config_path = guidance.algo_config_path

    # Context length is a per-model property — recipes are expected to set
    # `inference.context_pixel_frames` to match the trained N. Recipes that
    # lack the field fall back to 9 frames (= 1 + 2*stride with stride=4),
    # the context older exports were served with.
    context_pixel_frames, context_source = resolve_context_pixel_frames(wan, 2)
    check_context_pixel_frames(wan, context_pixel_frames)

    policy_action_chunk_horizon = wan.future_pixel_frames
    policy_n_action_steps = 16

    logging.info(
        f"WAN budget: N={wan.n_latent}, M={wan.m_latent}, stride={wan.stride}\n"
        f"  context_frames={context_pixel_frames}  [source: {context_source}; "
        f"max trained={wan.required_pixel_frames}]\n"
        f"  future_frames={wan.future_pixel_frames}\n"
        f"  action_chunk_horizon={policy_action_chunk_horizon}, "
        f"n_action_steps={policy_n_action_steps}\n"
        f"  sample_steps={eff_sample_steps}  "
        f"[yaml={yaml_sample_steps}, override={sample_steps_override}]\n"
        f"  lang_guidance={guidance.lang_guidance}  "
        f"[yaml={guidance.yaml_lang_guidance}, override={lang_guidance_override}]\n"
        f"  hist_guidance={guidance.hist_guidance}  "
        f"[yaml={guidance.yaml_hist_guidance}, override={hist_guidance_override}]\n"
        f"  control_view_keys={DROID_VIEW_KEYS}\n"
        f"  dynamics_run_id={dynamics_run_id}"
    )

    motion_planner_cfg = wan_planner_cfg(
        algo_config_path,
        eff_sample_steps,
        flow_planner_data_root,
        tracker_backend,
        cotracker_grid_size=cotracker_grid_size,
        megaflow_model_name=megaflow_model_name,
        megaflow_num_reg_refine=megaflow_num_reg_refine,
    )

    # prefer a local checkpoint (env var / release layout) over wandb resolution
    dynamics_model_cfg = local_or_wandb_dynamics_cfg(
        DEFAULT_DYNAMICS_CKPT, DYNAMICS_ENTITY, DYNAMICS_PROJECT, dynamics_run_id,
        label="DROID", env_var="VERA_DROID_DYNAMICS_CKPT",
    )
    controller_cfg = wan_controller_cfg()

    cfg = MotionPolicyDroidNativeCfg(
        name="motion_policy_droid_native",
        motion_planner=motion_planner_cfg,
        dynamics_model=dynamics_model_cfg,
        controller=controller_cfg,
        motion_plan_scale=MOTION_PLAN_SCALE,
        action_chunk_horizon=policy_action_chunk_horizon,
        n_action_steps=policy_n_action_steps,
        context_frames=context_pixel_frames,
        control_view_keys=DROID_VIEW_KEYS,
        text_conditioning=text_conditioning,
        debug_dump_model_name=infer_debug_dump_model_name(
            algo_config_path,
            wan.algorithm,
        ),
    )

    return MotionPolicyDroidNative(cfg, device=device)


