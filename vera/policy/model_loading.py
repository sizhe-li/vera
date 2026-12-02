"""Planner and dynamics-model loading for MotionPolicy."""
from __future__ import annotations

import warnings
from typing import Any, Dict, cast

from omegaconf import OmegaConf
from torch import Tensor

from vera.datasets.normalization import (
    denormalize_action,
    denormalize_jacobian_tensor,
)
from vera.models.inverse_dynamics.loading import build_dynamics_model
from vera.models.loading import load_legacy_checkpoint
from vera.planning.registry import build_motion_planner
from vera.training.registry import (
    resolve_algorithm_cfg,
    resolve_algorithm_instance,
)

from .motion_policy_loading import (
    _apply_wan_planner_overrides,
    _extract_normalization_metadata,
    _is_wan_motion_planner,
    _load_algorithm_config_from_path,
    _resolve_planner_checkpoint_and_config,
    _summarize_normalization_metadata,
    _write_resolved_algorithm_config,
    load_checkpoint,
)
from .motion_policy_types import ModelCheckpoint


def _build_runtime_algorithm(cfg):
    """Build IDMs as inference models; other algorithms come from the training registry."""
    model = build_dynamics_model(cfg)
    if model is not None:
        return model
    return resolve_algorithm_instance(resolve_algorithm_cfg(cfg))


class MotionPolicyLoadingMixin:
    def _load_model_from_checkpoint(
        self,
        ckpt_cfg: ModelCheckpoint,
        cfg_overrides: Dict[str, Any] | None = None,
    ):
        """Load a model from checkpoint using the algorithm registry."""
        run_path = f"{ckpt_cfg.entity}/{ckpt_cfg.project}/{ckpt_cfg.run_id}"

        ckpt_path, cfg_dict = load_checkpoint(ckpt_cfg, self.device)
        cfg = OmegaConf.create(cfg_dict)
        self._log(OmegaConf.to_yaml(cfg))

        algo_cfg_node = cfg.algorithm
        if cfg_overrides:
            flow_decoder_ckpt = cfg_overrides.pop("flow_decoder_ckpt", None)
            for key, value in cfg_overrides.items():
                OmegaConf.update(algo_cfg_node, key, value, merge=True)
            if flow_decoder_ckpt is not None:
                cfg_overrides["flow_decoder_ckpt"] = flow_decoder_ckpt

        # When loading WAN, resolve flow_decoder_ckpt to a local path if provided
        algo_name_from_cfg = algo_cfg_node.get("name", None) or getattr(
            algo_cfg_node, "name", None
        )
        if (
            algo_name_from_cfg == "wan_t2v"
            and cfg_overrides
            and cfg_overrides.get("flow_decoder_ckpt")
        ):
            flow_ckpt_cfg = cfg_overrides["flow_decoder_ckpt"]
            flow_ckpt_path, _ = load_checkpoint(flow_ckpt_cfg, self.device)
            OmegaConf.update(
                cfg, "algorithm.flow_decoder.ckpt_path", str(flow_ckpt_path), merge=True
            )
            OmegaConf.update(cfg, "algorithm.flow_decoder.enabled", True, merge=True)
            algo_cfg_node = cfg.algorithm

        # Inference-only world models (e.g. WAN) are built via motion planner factory;
        # trainable planners (e.g. DFOT) use the algorithm registry.
        algo_name_str = algo_name_from_cfg or "?"
        algo = build_motion_planner(algo_name_str, algo_cfg_node, device=self.device)
        if algo is not None:
            algo_name = algo_name_str
        else:
            algo = _build_runtime_algorithm(algo_cfg_node)
            algo_cfg = algo.cfg
            algo_name = (
                algo_cfg.get("name", "?")
                if isinstance(algo_cfg, dict)
                else getattr(algo_cfg, "name", "?")
            )

        # Load to CPU to avoid OOM for large checkpoints (e.g. WAN 14B). Then load_state_dict and move to device.
        state_dict = cast(
            Dict[str, Any],
            load_legacy_checkpoint(
                ckpt_path,
                map_location="cpu",
                mmap=True,
            )["state_dict"],
        )
        adapt_state_dict = getattr(algo, "_adapt_state_dict_for_compile", None)
        if callable(adapt_state_dict):
            state_dict = adapt_state_dict(state_dict)

        msg = cast(Any, algo).load_state_dict(
            cast(Dict[str, Any], state_dict), strict=False
        )
        algo = algo.to(self.device)

        setattr(
            algo,
            "_loaded_normalization_metadata",
            _extract_normalization_metadata(cfg_dict),
        )

        return algo, msg, run_path, algo_name

    def load_motion_planner(self):
        planner_cfg = self.cfg.motion_planner
        resolved_ckpt_path, config_dict, source = (
            _resolve_planner_checkpoint_and_config(
                planner_cfg,
                self.device,
                verbose=self._verbose_enabled(),
            )
        )

        cfg = OmegaConf.create(config_dict)
        algo_name_from_cfg = cfg.algorithm.get("name", None) or getattr(
            cfg.algorithm, "name", None
        )
        algo_cfg_node = cfg.algorithm
        planner_name = algo_name_from_cfg or "wan_t2v"
        is_wan = _is_wan_motion_planner(planner_name)

        if is_wan:
            _apply_wan_planner_overrides(
                cfg,
                planner_cfg,
                sample_steps=planner_cfg.diffusion_sampling_timesteps,
            )
            algo_cfg_node = cfg.algorithm

            resolved_config_path = _write_resolved_algorithm_config(algo_cfg_node)
            try:
                algo = cast(Any, build_motion_planner)(
                    planner_name,
                    algo_cfg_node,
                    device=self.device,
                    config_path=str(resolved_config_path),
                    ckpt_path=(
                        str(resolved_ckpt_path.resolve())
                        if resolved_ckpt_path is not None
                        else None
                    ),
                )
            finally:
                resolved_config_path.unlink(missing_ok=True)

            if algo is None:
                raise RuntimeError(
                    f"Failed to build WAN motion planner for algorithm '{planner_name}'."
                )
            algo_name = planner_name
            msg = "WanAllTrackerPipeline.from_config"
        else:
            OmegaConf.update(
                algo_cfg_node,
                "diffusion.sampling_timesteps",
                planner_cfg.diffusion_sampling_timesteps,
                merge=True,
            )
            algo = build_motion_planner(planner_name, algo_cfg_node, device=self.device)
            if algo is not None:
                algo_name = planner_name
            else:
                algo = _build_runtime_algorithm(algo_cfg_node)
                algo_cfg = algo.cfg
                algo_name = (
                    algo_cfg.get("name", "?")
                    if isinstance(algo_cfg, dict)
                    else getattr(algo_cfg, "name", "?")
                )

            if resolved_ckpt_path is not None:
                # Load to CPU to avoid OOM. Then load_state_dict and move model to device.
                state_dict = cast(
                    Dict[str, Any],
                    load_legacy_checkpoint(
                        resolved_ckpt_path,
                        map_location="cpu",
                        mmap=True,
                    )["state_dict"],
                )
                adapt_state_dict = getattr(algo, "_adapt_state_dict_for_compile", None)
                if callable(adapt_state_dict):
                    state_dict = adapt_state_dict(state_dict)
                msg = cast(Any, algo).load_state_dict(
                    cast(Dict[str, Any], state_dict), strict=False
                )
            else:
                msg = "raw init (no checkpoint)"

            algo = algo.to(self.device)
        self.motion_planner = algo
        self._motion_planner_normalization_meta = _extract_normalization_metadata(
            config_dict
        )
        setattr(
            algo,
            "_loaded_normalization_metadata",
            self._motion_planner_normalization_meta,
        )

        if source == "wandb" and planner_cfg.ckpt is not None:
            run_path = f"{planner_cfg.ckpt.entity}/{planner_cfg.ckpt.project}/{planner_cfg.ckpt.run_id}"
            opt = getattr(planner_cfg.ckpt, "option", "latest")
            self._log(
                f"Loaded motion planner from {run_path} (option={opt}, algo={algo_name}) – {msg}"
            )
        elif source == "local" and resolved_ckpt_path is not None:
            self._log(
                f"Loaded motion planner from {resolved_ckpt_path} (algo={algo_name}) – {msg}"
            )
        elif is_wan:
            config_name = planner_cfg.algorithm_config_path or "the default WAN config"
            self._log(
                f"Built motion planner from {config_name} (algo={algo_name}); "
                "weights from the checkpoint paths in that config"
            )
        else:
            warnings.warn(
                f"Motion planner {algo_name} was built without a checkpoint and keeps its "
                "initial weights",
                stacklevel=2,
            )

    def load_dynamics_model(self):
        dyn_cfg = self.cfg.dynamics_model
        local_path = getattr(dyn_cfg, "ckpt_path", None)
        if local_path is not None:
            from pathlib import Path as _Path
            ckpt_path = _Path(local_path)
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Dynamics checkpoint not found: {ckpt_path}")
            for _name in ("config.yaml", "config.yml", "run_config.yaml"):
                sidecar = ckpt_path.parent / _name
                if sidecar.exists():
                    break
            else:
                raise FileNotFoundError(
                    f"No config.yaml / run_config.yaml found next to {ckpt_path}. "
                    "Place a run_config.yaml (wandb run.config dump) alongside the ckpt."
                )
            cfg_dict = _load_algorithm_config_from_path(sidecar)
            algo = _build_runtime_algorithm(OmegaConf.create(cfg_dict).algorithm)
            algo_cfg = algo.cfg
            state_dict = cast(Dict[str, Any], load_legacy_checkpoint(
                ckpt_path, map_location="cpu", mmap=True
            )["state_dict"])
            # Adapt torch.compile-prefixed keys (model.* <-> model._orig_mod.*) exactly as
            # the wandb checkpoint path does — a no-op when algo.cfg.compile is False. Without
            # this, a ckpt trained with compile=true silently fails to load (all keys unmatched
            # under strict=False) and the IDM runs at random init. Assert a clean load so this
            # can never fail silently again.
            if hasattr(algo, "_adapt_state_dict_for_compile"):
                state_dict = algo._adapt_state_dict_for_compile(state_dict)
            missing, unexpected = algo.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"local dynamics load mismatch for {ckpt_path.name}: "
                    f"missing={len(missing)} unexpected={len(unexpected)} "
                    f"(first missing: {list(missing)[:3]}, first unexpected: {list(unexpected)[:3]})"
                )
            algo = algo.to(self.device)
            setattr(algo, "_loaded_normalization_metadata",
                    _extract_normalization_metadata(cfg_dict))
            self.dynamics_model = algo
            msg = f"local:{ckpt_path.name}"
            run_path = str(ckpt_path)
            algo_name = getattr(algo_cfg, "name", "?") if not isinstance(algo_cfg, dict) else algo_cfg.get("name", "?")
        else:
            self.dynamics_model, msg, run_path, algo_name = (
                self._load_model_from_checkpoint(dyn_cfg.ckpt)
            )
        self._dynamics_normalization_meta = getattr(
            self.dynamics_model,
            "_loaded_normalization_metadata",
            {},
        )
        self.robot_name = getattr(self.dynamics_model.cfg, "robot_name", "unknown")
        option = getattr(getattr(dyn_cfg, "ckpt", None), "option", "local")
        self._log(
            f"Loaded dynamics model from {run_path} "
            f"(option={option}, algo={algo_name}) – {msg}"
        )

    def _check_normalization_compatibility(self) -> None:
        mode = getattr(self.cfg, "normalization_compatibility_mode", "warn")
        if mode == "off":
            return

        planner_meta = self._motion_planner_normalization_meta or {}
        dynamics_meta = self._dynamics_normalization_meta or {}
        if not planner_meta or not dynamics_meta:
            return

        compare_keys = [
            "oflow_scale",
            "oflow_std",
            "oflow_abs_scale",
            "flow_normalization_space",
            "flow_normalization_mode",
            "action_normalization_mode",
            "action_pre_scale",
            "action_abs_scale",
        ]
        mismatches: list[str] = []
        for key in compare_keys:
            left = planner_meta.get(key)
            right = dynamics_meta.get(key)
            if left is None or right is None:
                continue
            if left != right:
                mismatches.append(f"{key}: planner={left} dynamics={right}")

        if not mismatches:
            return

        message = (
            "Motion planner and dynamics model advertise different normalization metadata. "
            "Runtime behavior is unchanged and still uses legacy scaled units by default, "
            "but mixed-unit models can silently distort action magnitudes.\n"
            f"planner: {_summarize_normalization_metadata(planner_meta)}\n"
            f"dynamics: {_summarize_normalization_metadata(dynamics_meta)}\n"
            f"mismatches: {', '.join(mismatches)}"
        )
        if mode == "error":
            raise RuntimeError(message)
        warnings.warn(message, stacklevel=2)

    def get_dynamics_normalization_metadata(self) -> dict[str, Any]:
        return dict(self._dynamics_normalization_meta)

    def get_wire_metadata(self) -> dict[str, Any]:
        """Handshake metadata for the deploy protocol (gripperless base policy, e.g. PushT/DROID).

        Mirrors ``MotionPolicyGripper.get_wire_metadata`` minus the gripper gating. The base
        policy emits the controller's solved action chunk as-is (no env-metric re-scaling /
        gating), so ``actions_already_metric=False``: any embodiment-specific unit conversion
        (e.g. the PushT runner's ``actions_vel_scale``) is the client/runner's job, not the
        policy's. ``gripper_dim_index=-1`` (no gripper channel). Used by the adapter factory's
        ``_build_server_config`` for the on-the-wire handshake.
        """
        meta = self.get_dynamics_normalization_metadata()
        abs_scale = [float(x) for x in meta.get("action_abs_scale", []) or []]
        return {
            "action_mode": str(meta.get("action_mode", "velocity")),
            "action_abs_scale": abs_scale,
            "dim_u": len(abs_scale) or int(getattr(self.cfg, "action_dim", 0) or 2),
            "gripper_dim_index": -1,
            "actions_already_metric": False,
            "context_frames": int(self.context_frames),
            "action_chunk_horizon": int(self.cfg.action_chunk_horizon),
            "n_action_steps": int(self.cfg.n_action_steps),
            "current_tracker_backend": str(
                getattr(self.cfg.motion_planner, "tracker_backend", "none")
            ),
        }

    def denormalize_dynamics_action(self, du_model: Tensor) -> Tensor:
        return denormalize_action(
            du_model,
            du_scale=float(self._dynamics_normalization_meta.get("du_scale", 1.0)),
            action_mean=self._dynamics_normalization_meta.get("action_mean"),
            action_std=self._dynamics_normalization_meta.get("action_std"),
            action_min=self._dynamics_normalization_meta.get("action_min"),
            action_max=self._dynamics_normalization_meta.get("action_max"),
            action_abs_scale=self._dynamics_normalization_meta.get("action_abs_scale"),
        )

    def denormalize_dynamics_jacobian(self, jacobian_scaled: Tensor) -> Tensor:
        cmd_dim = int(jacobian_scaled.shape[-4]) if jacobian_scaled.ndim >= 5 else 0
        return denormalize_jacobian_tensor(
            jacobian_scaled,
            self._dynamics_normalization_meta,
            cmd_dim=cmd_dim,
        )
