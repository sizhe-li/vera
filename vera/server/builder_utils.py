"""Shared steps of the WAN policy builders (MimicGen, DROID, Allegro).

Each builder keeps its own defaults; these functions only read the planner config, resolve the
sampling settings and build the planner, dynamics and controller configs the same way.
"""

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from omegaconf import OmegaConf

from vera.policy.motion_policy_loading import _load_algorithm_config_from_path
from vera.policy.motion_policy_types import (
    ControllerCfg,
    DynamicsCfg,
    ModelCheckpoint,
    PlannerCfg,
)


@dataclass
class WanPlannerConfig:
    """A loaded WAN algo config and its latent budget."""

    cfg: Any
    stride: int
    n_latent: int
    m_latent: int

    @property
    def algorithm(self) -> Any:
        return self.cfg.algorithm

    @property
    def required_pixel_frames(self) -> int:
        """Pixel frames that decode to the N context latents the model was trained on."""
        return 1 + (self.n_latent - 1) * self.stride

    @property
    def future_pixel_frames(self) -> int:
        return self.m_latent * self.stride


def load_wan_planner_config(algo_config_path: str) -> WanPlannerConfig:
    cfg = OmegaConf.create(_load_algorithm_config_from_path(algo_config_path))
    algorithm = cfg.algorithm
    return WanPlannerConfig(
        cfg=cfg,
        stride=int(algorithm.vae.stride[0]),
        n_latent=int(algorithm.diffusion_forcing.N),
        m_latent=int(algorithm.diffusion_forcing.M),
    )


def resolve_sample_steps(
    wan: WanPlannerConfig, override: int | None, default: int
) -> tuple[int, int]:
    """Return (steps to use, steps in the yaml); the override wins when given."""
    yaml_steps = int(getattr(wan.algorithm, "sample_steps", default))
    return (override if override is not None else yaml_steps), yaml_steps


class Guidance(NamedTuple):
    algo_config_path: str
    lang_guidance: float
    hist_guidance: float
    yaml_lang_guidance: float
    yaml_hist_guidance: float


def apply_guidance_overrides(
    wan: WanPlannerConfig,
    algo_config_path: str,
    lang_guidance_override: float | None,
    hist_guidance_override: float | None,
) -> Guidance:
    """Resolve language and history guidance (0 when the yaml has none).

    MotionPolicy reloads the algo config from its path, so when an override differs from the
    yaml the updated config is written to a temporary yaml and that path is returned.
    """
    yaml_lang = float(getattr(wan.algorithm, "lang_guidance", 0.0))
    yaml_hist = float(getattr(wan.algorithm, "hist_guidance", 0.0))
    lang = lang_guidance_override if lang_guidance_override is not None else yaml_lang
    hist = hist_guidance_override if hist_guidance_override is not None else yaml_hist

    if (lang != yaml_lang) or (hist != yaml_hist):
        OmegaConf.update(wan.cfg, "algorithm.lang_guidance", lang, merge=True)
        OmegaConf.update(wan.cfg, "algorithm.hist_guidance", hist, merge=True)
        tmp = tempfile.NamedTemporaryFile(suffix=".yaml", delete=False)
        tmp.close()
        OmegaConf.save(wan.cfg.algorithm, tmp.name)
        algo_config_path = tmp.name
        logging.info(
            f"[runtime override] wrote {algo_config_path}: "
            f"lang_guidance={lang} (yaml {yaml_lang}), "
            f"hist_guidance={hist} (yaml {yaml_hist})"
        )
    return Guidance(algo_config_path, lang, hist, yaml_lang, yaml_hist)


def resolve_context_pixel_frames(
    wan: WanPlannerConfig, default_latents: int
) -> tuple[int, str]:
    """Context length from ``inference.context_pixel_frames``, else ``1 + default_latents * stride``.

    Returns the frame count and where it came from.
    """
    field = OmegaConf.select(wan.algorithm, "inference.context_pixel_frames", default=None)
    if field is None:
        frames = 1 + default_latents * wan.stride
        return frames, f"default (1 + {default_latents}*stride = {frames})"
    return int(field), "yaml inference.context_pixel_frames"


def check_context_pixel_frames(wan: WanPlannerConfig, context_pixel_frames: int) -> None:
    """Reject a context that does not tile as 1 + k*stride; warn when it exceeds the trained N.

    The VAE encodes frames into latents in groups of ``stride``, so any other length would be
    trimmed to the nearest valid one without notice.
    """
    stride = wan.stride
    if (context_pixel_frames - 1) % stride != 0:
        valid = ", ".join(str(1 + k * stride) for k in (2, 5, wan.n_latent - 1))
        raise ValueError(
            f"context_pixel_frames={context_pixel_frames} is not VAE-temporally valid for "
            f"stride={stride}: (context_pixel_frames - 1) must be divisible by "
            f"{stride}. Use one of: {valid} (= max trained {wan.required_pixel_frames})."
        )
    if context_pixel_frames > wan.required_pixel_frames:
        logging.warning(
            f"context_pixel_frames={context_pixel_frames} exceeds the model's "
            f"trained max {wan.required_pixel_frames}; the planner will trim it."
        )


def default_flow_planner_data_root(algo_config_path: str) -> str:
    """Folder that relative checkpoint paths in the algo config are read against: its own."""
    return str(Path(algo_config_path).parent)


def wan_planner_cfg(
    algo_config_path: str,
    sample_steps: int,
    flow_planner_data_root: str,
    tracker_backend: str,
    **tracker_kwargs: Any,
) -> PlannerCfg:
    """PlannerCfg for a WAN planner with the tracker settings all WAN builders use."""
    return PlannerCfg(
        ckpt=None,
        ckpt_path=None,
        algorithm_config_path=algo_config_path,
        diffusion_sampling_timesteps=sample_steps,
        flow_planner_data_root=flow_planner_data_root,
        tracker_backend=tracker_backend,
        tracker_enabled=True,
        tracker_return_visualization=True,
        alltracker_enabled=True,
        alltracker_return_visualization=True,
        alltracker_chunk_size=None,
        alltracker_rate=2,
        alltracker_query_frame=0,
        alltracker_inference_iters=4,
        alltracker_conf_thr=0.6,
        alltracker_bkg_opacity=0.0,
        **tracker_kwargs,
    )


def wandb_dynamics_cfg(entity: str, project: str, run_id: str) -> DynamicsCfg:
    return DynamicsCfg(
        ckpt=ModelCheckpoint(
            entity=entity,
            project=project,
            run_id=run_id,
            option="latest",
            force_redownload=False,
        ),
    )


def local_or_wandb_dynamics_cfg(
    local_ckpt: str | None,
    entity: str,
    project: str,
    run_id: str | None,
    *,
    label: str,
    env_var: str,
) -> DynamicsCfg:
    """Load the local IDM checkpoint when the file exists, else the W&B run ``run_id``.

    W&B is used only when a run id is given; with neither, this stops with an error.
    """
    if local_ckpt and Path(local_ckpt).exists():
        logging.info("%s IDM: local ckpt %s", label, local_ckpt)
        return DynamicsCfg(ckpt_path=local_ckpt)
    if not run_id:
        where = f" at {local_ckpt}" if local_ckpt else ""
        raise FileNotFoundError(
            f"{label} IDM checkpoint not found{where}. Set {env_var} to a model.ckpt with its "
            "config.yaml next to it, or pass --dynamics-run-id to load a W&B run."
        )
    logging.info("%s IDM: wandb run %s/%s/%s", label, entity, project, run_id)
    return wandb_dynamics_cfg(entity, project, run_id)


def infer_debug_dump_model_name(algo_config_path: str, wan_algo_cfg: Any) -> str:
    """Model label of the debug dumps: the config's ``debug_dump_model_name``, else the algo
    config's file name (its folder name for a checkpoint's ``algo_config.yaml``), else the folder
    or file name of ``model.tuned_ckpt_path``."""
    explicit = OmegaConf.select(wan_algo_cfg, "debug_dump_model_name", default=None)
    if explicit:
        return str(explicit)
    cfg_path = Path(str(algo_config_path))
    cfg_stem = cfg_path.stem
    if cfg_stem == "algo_config" and cfg_path.parent.name:
        return cfg_path.parent.name
    if cfg_stem and not cfg_stem.startswith("tmp"):
        return cfg_stem
    tuned = OmegaConf.select(wan_algo_cfg, "model.tuned_ckpt_path", default=None)
    if tuned:
        ckpt = Path(str(tuned))
        if ckpt.name in {"video_model.ckpt", "model.ckpt", "latest.ckpt", "last.ckpt"}:
            return ckpt.parent.name
        return ckpt.stem
    return cfg_stem or "model_unknown"


def wan_controller_cfg() -> ControllerCfg:
    """Controller settings shared by the WAN policies."""
    return ControllerCfg(
        lam=0.0,
        clip_du=10000.0,
        action_scale=1.0,
        smoothing=0.0,
        weight_flow_thresh=0.0,
    )
