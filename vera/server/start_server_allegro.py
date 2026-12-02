"""Build the MotionPolicyAllegro that the Allegro hand server runs.

``python -m vera.server.start_vera_server --embodiment allegro`` serves
``build_policy`` over the websocket protocol. The policy emits
training-normalized [-1, 1] du; MotionPolicyAllegro denormalizes it with the
dynamics-checkpoint normalization metadata before returning, so what goes
over the wire is already a physical 16-DOF joint delta in radians. The client
adds it to its joint reference to get the absolute joint target.

Usage:
    python -m vera.server.start_vera_server --embodiment allegro --port 8767 \\
        --algo-config <planner folder>/algo_config.yaml \\
        --dynamics-run-id <dynamics run id>

Both flags are required; there is no default planner or IDM. Instead of
--dynamics-run-id, VERA_ALLEGRO_DYNAMICS_CKPT can point at a local IDM
model.ckpt with its config.yaml next to it, which then takes precedence.
VERA_DYNAMICS_ENTITY and VERA_DYNAMICS_PROJECT set the W&B project of the
dynamics run. The controller uses the three views camera_0, camera_1 and
camera_2 of the Allegro-Sim environment in allegro_env/ (docs/ALLEGRO.md);
VERA_ALLEGRO_CONTROL_VIEWS lists other camera names, comma-separated.
"""

import faulthandler
import logging
import os

import torch

from vera.policy.motion_policy_allegro import (
    MotionPolicyAllegro,
    MotionPolicyAllegroCfg,
)
from vera.server.builder_utils import (
    apply_guidance_overrides,
    default_flow_planner_data_root,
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

# ── Dynamics (Jacobian) checkpoints ────────────────────────────────
DYNAMICS_ENTITY = os.environ.get("VERA_DYNAMICS_ENTITY", "your-wandb-entity")
DYNAMICS_PROJECT = os.environ.get("VERA_DYNAMICS_PROJECT", "jacobian-learning")
DEFAULT_DYNAMICS_RUN_ID = None

# Local IDM checkpoint hook: VERA_ALLEGRO_DYNAMICS_CKPT points at a model.ckpt with a
# config.yaml sidecar next to it. If the path exists we load it directly and skip wandb
# resolution entirely.
DEFAULT_DYNAMICS_CKPT = os.environ.get("VERA_ALLEGRO_DYNAMICS_CKPT")

# ── Runtime defaults ───────────────────────────────────────────────
DIFFUSION_SAMPLING_TIMESTEPS = 40
MOTION_PLAN_SCALE = 3.0

# ── Allegro camera views (the three cameras of the simulated hand, in the
# width-concat order the runner sends them) ─────────────────────────
ALLEGRO_VIEW_KEYS = ["camera_0", "camera_1", "camera_2"]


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
    alltracker_temporal_stride: int = 4,
    motion_plan_scale: float = MOTION_PLAN_SCALE,
    n_action_steps: int = 8,
    control_view_keys: list[str] | None = None,
) -> MotionPolicyAllegro:
    faulthandler.enable(all_threads=True)
    if not algo_config_path:
        raise ValueError("the Allegro server needs --algo-config, the planner's algo_config.yaml")
    flow_planner_data_root = flow_planner_data_root or default_flow_planner_data_root(
        algo_config_path
    )

    wan = load_wan_planner_config(algo_config_path)

    eff_sample_steps, yaml_sample_steps = resolve_sample_steps(
        wan, sample_steps_override, DIFFUSION_SAMPLING_TIMESTEPS
    )
    guidance = apply_guidance_overrides(
        wan, algo_config_path, lang_guidance_override, hist_guidance_override
    )
    algo_config_path = guidance.algo_config_path

    context_pixel_frames, context_source = resolve_context_pixel_frames(wan, 2)

    policy_action_chunk_horizon = wan.future_pixel_frames
    policy_n_action_steps = int(n_action_steps)

    _env_views = os.environ.get("VERA_ALLEGRO_CONTROL_VIEWS")
    if _env_views:
        control_view_keys = [v.strip() for v in _env_views.split(",") if v.strip()]
    resolved_view_keys = list(control_view_keys) if control_view_keys else ALLEGRO_VIEW_KEYS

    logging.info(
        f"WAN budget: N={wan.n_latent}, M={wan.m_latent}, stride={wan.stride}\n"
        f"  context_frames={context_pixel_frames}  [source: {context_source}; "
        f"max trained={wan.required_pixel_frames}]\n"
        f"  future_frames={wan.future_pixel_frames}\n"
        f"  action_chunk_horizon={policy_action_chunk_horizon}, "
        f"n_action_steps={policy_n_action_steps}\n"
        f"  sample_steps={eff_sample_steps}  "
        f"[yaml={yaml_sample_steps}, override={sample_steps_override}]\n"
        f"  lang_guidance={guidance.lang_guidance}\n"
        f"  hist_guidance={guidance.hist_guidance}\n"
        f"  alltracker_temporal_stride={max(1, int(alltracker_temporal_stride))}\n"
        f"  motion_plan_scale={motion_plan_scale}\n"
        f"  control_view_keys={resolved_view_keys}\n"
        f"  dynamics_run_id={dynamics_run_id}"
    )

    motion_planner_cfg = wan_planner_cfg(
        algo_config_path,
        eff_sample_steps,
        flow_planner_data_root,
        tracker_backend,
        alltracker_temporal_stride=max(1, int(alltracker_temporal_stride)),
        cotracker_grid_size=cotracker_grid_size,
        megaflow_model_name=megaflow_model_name,
        megaflow_num_reg_refine=megaflow_num_reg_refine,
    )
    dynamics_model_cfg = local_or_wandb_dynamics_cfg(
        DEFAULT_DYNAMICS_CKPT, DYNAMICS_ENTITY, DYNAMICS_PROJECT, dynamics_run_id,
        label="ALLEGRO", env_var="VERA_ALLEGRO_DYNAMICS_CKPT",
    )
    controller_cfg = wan_controller_cfg()

    cfg = MotionPolicyAllegroCfg(
        name="motion_policy_allegro",
        motion_planner=motion_planner_cfg,
        dynamics_model=dynamics_model_cfg,
        controller=controller_cfg,
        motion_plan_scale=motion_plan_scale,
        action_chunk_horizon=policy_action_chunk_horizon,
        n_action_steps=policy_n_action_steps,
        context_frames=context_pixel_frames,
        control_view_keys=resolved_view_keys,
        text_conditioning=text_conditioning,
    )

    return MotionPolicyAllegro(cfg, device=device)


