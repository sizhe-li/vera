"""Per-embodiment adapter factory.

``make_adapter(embodiment=...)`` builds the two-stage policy for one embodiment
(DROID, Allegro, MimicGen or PushT), reads its on-the-wire metadata, and wraps it in a
``VeraPolicyAdapter`` ready to hand to ``WebsocketPolicyServer``. Each embodiment carries its
own planner ckpt (via ``algo_config_path``) and jacobian/IDM ckpt (a local checkpoint, or a W&B
run via ``dynamics_run_id``).

Swapping the planner, e.g. to the cross-embodiment omni-wan, is **one argument**: pass
``algo_config_path=<its algo_config.yaml>`` (and, if it comes with its own IDM,
``dynamics_run_id=<IDM run id>``). Nothing else changes — the adapter/transport are
model-agnostic.

    from vera.server.protocol.adapter_factory import make_adapter
    adapter = make_adapter("droid", text="pick up the red block")          # per-embodiment WAN
    adapter = make_adapter("droid", algo_config_path=OTHER_ALGO_CONFIG)    # <- swap the planner
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Dict, List, Optional

from vera.server.protocol.server_config import VeraServerConfig
from vera.server.protocol.vera_policy_adapter import VeraPolicyAdapter

# Repo root — for provenance stamping.
_REPO_DIR = str(Path(__file__).resolve().parents[3])


@dataclasses.dataclass(frozen=True)
class _EmbodimentSpec:
    builder_module: str          # module exposing build_policy(device, ...)
    view_keys: List[str]         # width-concat order advertised to the controller
    proprio_keys: List[str]      # informational: what proprio the controller should send
    action_space: str            # default action_space label (overridden by wire meta if present)
    control_dt: float            # s/action — controller cadence (15 Hz -> 1/15)
    is_causal: bool              # causal vs bidirectional planner — informational


# DROID FR3 (native du) and Allegro hand. Both build_policy() share the same core kwargs and
# both policies expose get_wire_metadata() + predict_action_chunk().
_EMBODIMENTS: Dict[str, _EmbodimentSpec] = {
    "droid": _EmbodimentSpec(
        builder_module="vera.server.start_server_droid",
        view_keys=["varied_1", "varied_2", "hand"],
        proprio_keys=["q_robot", "eef_pos", "eef_quat", "gripper_qpos"],
        action_space="cartesian_delta",
        control_dt=1.0 / 15.0,
        is_causal=False,
    ),
    "allegro": _EmbodimentSpec(
        builder_module="vera.server.start_server_allegro",
        view_keys=["camera_0", "camera_1", "camera_2"],
        proprio_keys=["q_robot"],
        action_space="joint_position",
        control_dt=1.0 / 15.0,
        is_causal=False,
    ),
    # MIMICGEN sim: cross-embodiment WAN planner + mimicgen Jacobian (MotionPolicyGripper). 2 views
    # (agentview + wrist), context padded 256->576 black-right by the policy. eef-delta actions.
    "mimicgen": _EmbodimentSpec(
        builder_module="vera.server.start_server_mimicgen",
        view_keys=["agentview_image", "robot0_eye_in_hand_image"],
        proprio_keys=["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"],
        action_space="eef_delta",
        control_dt=1.0 / 20.0,
        is_causal=False,
    ),
    # PUSHT sim: DFoT planner + Jacobian IDM (gripperless base MotionPolicy). Single image view,
    # 2D position-delta du (no gripper -> gripper_dim_index=-1). LOCAL ckpts. The runner
    # integrates du -> position-velocity (actions_vel_scale).
    "pusht": _EmbodimentSpec(
        builder_module="vera.server.start_server_pusht",
        view_keys=["image"],
        proprio_keys=[],
        action_space="pos",
        control_dt=1.0 / 10.0,
        is_causal=False,
    ),
}


def available_embodiments() -> List[str]:
    return sorted(_EMBODIMENTS)


def _checkpoint_source(model_cfg: Any) -> str:
    """Local checkpoint, wandb run or algorithm config that a PlannerCfg / DynamicsCfg loads."""
    if getattr(model_cfg, "ckpt_path", None):
        return str(Path(model_cfg.ckpt_path).resolve())
    ckpt = getattr(model_cfg, "ckpt", None)
    if ckpt is not None:
        return f"{ckpt.entity}/{ckpt.project}/{ckpt.run_id}"
    return str(getattr(model_cfg, "algorithm_config_path", None) or "")


def _idm_label(dynamics_cfg: Any) -> str:
    """Handshake label of the IDM: the bundle folder of a local checkpoint, else the W&B run id."""
    if getattr(dynamics_cfg, "ckpt_path", None):
        return Path(dynamics_cfg.ckpt_path).resolve().parent.name
    ckpt = getattr(dynamics_cfg, "ckpt", None)
    return str(ckpt.run_id) if ckpt is not None else ""


def _built_tracker_backend(policy: Any) -> Optional[str]:
    """Backend of the tracker the planner runs on its videos, or None for planners without one."""
    planner = getattr(policy, "motion_planner", None)
    tracker_backend = getattr(planner, "motion_tracker_backend", None)
    return tracker_backend() if tracker_backend is not None else None


def _optional(value: Any, kind: Any) -> Any:
    return None if value is None else kind(value)


def _solve_settings(policy: Any) -> Dict[str, Any]:
    """Settings of the builder that change the actions: the planner's guidance scales, the
    planned steps per replan, the plan scale, the control views and the solve's settings."""
    policy_cfg = getattr(policy, "cfg", None)
    planner = getattr(policy, "motion_planner", None)
    guidance_target = getattr(planner, "_model", planner)
    controller = getattr(policy_cfg, "controller", None)
    views = getattr(policy_cfg, "control_view_keys", None)
    settings = {
        "action_chunk_horizon": _optional(getattr(policy_cfg, "action_chunk_horizon", None), int),
        "lang_guidance": _optional(getattr(guidance_target, "lang_guidance", None), float),
        "hist_guidance": _optional(getattr(guidance_target, "hist_guidance", None), float),
        "motion_plan_scale": _optional(getattr(policy_cfg, "motion_plan_scale", None), float),
        "control_view_keys": None if views is None else [str(view) for view in views],
    }
    for key in ("lam", "action_scale", "clip_du", "smoothing", "weight_flow_thresh"):
        settings[key] = _optional(getattr(controller, key, None), float)
    return settings


def _build_server_config(
    policy: Any,
    spec: _EmbodimentSpec,
    *,
    embodiment: str,
    planner_model: str,
    idm_model: str,
    needs_prompt: bool,
    run_dir: str,
    action_horizon: int,
    static_context_anneal: bool = False,
) -> VeraServerConfig:
    """Translate the policy's on-the-wire metadata into the declared VeraServerConfig.

    ``action_horizon`` is the DEPLOY chunk size the controller plays per call (default 10 @ 15Hz),
    which is independent of — and usually smaller than — the planner's full future-frame budget
    (``action_chunk_horizon``, e.g. 24). The planner still predicts its full budget; we execute
    the first ``action_horizon`` actions, then refill. ``planner_budget`` is advertised for info.
    """
    meta = policy.get_wire_metadata()
    action_dim = int(meta.get("dim_u") or len(meta.get("action_abs_scale", [])) or 8)
    abs_scale = [float(x) for x in meta.get("action_abs_scale", [])]
    policy_cfg = getattr(policy, "cfg", None)
    planner_cfg = getattr(policy_cfg, "motion_planner", None)
    planner = _checkpoint_source(planner_cfg)
    return VeraServerConfig.from_runtime(
        repo_dir=_REPO_DIR,
        run_dir=run_dir,
        image_resolution=None,                       # client resizes per view before width-concat
        view_keys=list(spec.view_keys),
        view_widths=[],                              # per-view widths are client-declared
        proprio_keys=list(spec.proprio_keys),
        needs_prompt=needs_prompt,
        action_space=str(meta.get("action_mode") or spec.action_space),
        action_horizon=action_horizon,
        context_frames=int(meta.get("context_frames", 9)),
        action_dim=action_dim,
        control_dt=spec.control_dt,
        gripper_is_raw=True,
        actions_already_metric=bool(meta.get("actions_already_metric", False)),
        action_abs_scale=abs_scale,
        gripper_dim_index=int(meta.get("gripper_dim_index", -1)),
        embodiment=embodiment,
        planner_model=planner_model or planner,
        idm_model=idm_model,
        is_causal=spec.is_causal,
        planner=planner,
        idm=_checkpoint_source(getattr(policy_cfg, "dynamics_model", None)),
        tracker_built=_built_tracker_backend(policy),
        sample_steps=getattr(planner_cfg, "diffusion_sampling_timesteps", None),
        n_action_steps=getattr(policy_cfg, "n_action_steps", None),
        static_context_anneal=static_context_anneal,
        **_solve_settings(policy),
    )


def make_adapter(
    embodiment: str,
    *,
    device: Any = None,
    algo_config_path: Optional[str] = None,     # <- planner algo_config.yaml (per-embodiment default)
    dynamics_run_id: Optional[str] = None,      # jacobian/IDM W&B run id, used without a local ckpt
    text: Optional[str] = None,
    sample_steps: Optional[int] = None,
    action_horizon: int = 10,                   # deploy chunk size (actions/call); user default 10
    run_dir: str = "",
    static_context_anneal: bool = False,        # adapter option, see VeraPolicyAdapter
    **build_kwargs: Any,
) -> VeraPolicyAdapter:
    """Build the policy for ``embodiment`` and wrap it in a VeraPolicyAdapter.

    ``algo_config_path`` selects the planner ckpt — point it at another planner's
    algo_config.yaml to swap models with no other change. ``action_horizon`` is the chunk the controller
    plays per call (default 10 @ 15 Hz); the planner still predicts its full future budget and we
    execute the first ``action_horizon`` actions. Extra ``build_kwargs`` pass straight to the
    embodiment's ``build_policy`` (e.g. ``tracker_backend``, ``lang_guidance_override``).
    """
    import importlib

    if embodiment not in _EMBODIMENTS:
        raise KeyError(f"unknown embodiment {embodiment!r}; have {available_embodiments()}")
    spec = _EMBODIMENTS[embodiment]
    mod = importlib.import_module(spec.builder_module)

    if device is None:
        import torch
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    policy = mod.build_policy(
        device,
        algo_config_path=algo_config_path,
        dynamics_run_id=dynamics_run_id or getattr(mod, "DEFAULT_DYNAMICS_RUN_ID", None),
        text_conditioning=text,
        sample_steps_override=sample_steps,
        **build_kwargs,
    )

    # Chunk-commit size: the adapter's per-call default must not exceed the policy's own
    # per-plan commit budget (cfg.n_action_steps), or the two disagree on how many actions a
    # client plays between replans. The configure path already moves them together
    # (websocket_policy_server._sync_action_horizon); apply the same rule at build time so a
    # freshly launched server serves the builder's configured commit size.
    policy_n_action_steps = getattr(getattr(policy, "cfg", None), "n_action_steps", None)
    if policy_n_action_steps:
        action_horizon = max(1, min(int(action_horizon), int(policy_n_action_steps)))

    # Advertise the IDM the builder actually resolved: a local checkpoint is labelled with its
    # bundle directory name, a W&B checkpoint with its run id.
    idm_label = _idm_label(getattr(getattr(policy, "cfg", None), "dynamics_model", None))

    config = _build_server_config(
        policy, spec,
        embodiment=embodiment,
        planner_model=str(algo_config_path or ""),
        idm_model=idm_label,
        needs_prompt=text is not None,
        run_dir=run_dir,
        action_horizon=action_horizon,
        static_context_anneal=static_context_anneal,
    )
    return VeraPolicyAdapter(
        policy, config, default_execute_horizon=action_horizon,
        static_context_anneal=static_context_anneal,
    )
