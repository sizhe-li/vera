from collections import deque
import logging
import queue
import threading
from pathlib import Path
import warnings
from typing import Any, Dict, Tuple, cast

import numpy as np
import torch
from einops import rearrange
from omegaconf import ListConfig
from torch import Tensor

from vera.models.inverse_dynamics.jacobian.base import (
    InputObservation as JacobianInputObservation,
)
from vera.tracking import visualization as alltracker

from .base_policy import (
    BasePolicy,
    PolicyObservation,
    PolicyOutput,
    populate_queues,
)
from .cartesian_policy_support import AdaptiveChannelState
from .diagnostics import MotionPolicyDiagnosticsMixin
from .model_loading import MotionPolicyLoadingMixin
from .motion_policy_adaptive import MotionPolicyAdaptiveMixin
from .motion_policy_types import JacobianController, MotionPolicyCfg
from .motion_policy_visualization import MotionPolicyVisualizationMixin
from .multiview import MotionPolicyMultiviewMixin

# Re-exported for the server builders, which import them from this module.
from .motion_policy_loading import _load_algorithm_config_from_path  # noqa: F401
from .motion_policy_types import (  # noqa: F401
    ControllerCfg,
    DynamicsCfg,
    ModelCheckpoint,
    PlannerCfg,
)


UNSET = object()

logger = logging.getLogger(__name__)


def _maybe_print(enabled: bool, *args, **kwargs) -> None:
    if enabled:
        print(*args, **kwargs)


# ================================================================
# Motion Policy
# ================================================================


class MotionPolicy(
    MotionPolicyLoadingMixin,
    MotionPolicyMultiviewMixin,
    MotionPolicyDiagnosticsMixin,
    MotionPolicyAdaptiveMixin,
    MotionPolicyVisualizationMixin,
    BasePolicy,
):
    """
    image → flow plan → dense target → Jacobian → calibrated controller → action
    """

    cfg: MotionPolicyCfg
    motion_planner: Any  # from registry (e.g. DFoTMotionPolicyJoint)
    dynamics_model: Any  # from registry (e.g. JacobianVanilla)
    robot_name: str

    # Which side of the multiview canvas a cross-embodiment model's black view-padding sits on. Used to crop
    # the pad off the dream so view separation is geometric (default "right", the cross-embodiment planner's view_pad_position).
    _view_pad_position: str = "right"

    def __init__(self, cfg: MotionPolicyCfg, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self._motion_planner_normalization_meta: dict[str, Any] = {}
        self._dynamics_normalization_meta: dict[str, Any] = {}

        self.load_motion_planner()
        self.load_dynamics_model()
        self._check_normalization_compatibility()

        self.controller = JacobianController(cfg.controller)

        self._queues: Dict[str, deque] = {}
        # Queues for joint (video) model: one action and one vis frame per step.
        self._action_queue: deque = deque()
        self._vis_queue: deque = deque()
        self._feedback_queue: deque = deque()
        self._feedback_tracker = None
        self._adaptive_mismatch_ema = 0.0
        self._adaptive_channel_state = AdaptiveChannelState()
        self._adaptive_last_feedback: dict[str, Any] | None = None
        self._last_action_feedback_payload: dict[str, Any] | None = None
        self._debug_dump_run_dir: Path | None = None
        self._debug_dump_chunk_idx = 0
        self._debug_dump_bytes_written = 0
        self._debug_dump_warned = False
        # Async chunk-save: a single daemon writer thread drains a bounded queue so the
        # zlib compress + npz write never blocks the inference critical path (the chunk
        # is returned to the client immediately; the save happens off-thread). The lock
        # guards the run-state counters / budget reservation shared with the writer.
        self._debug_dump_lock = threading.Lock()
        self._debug_dump_queue: "queue.Queue | None" = None
        self._debug_dump_thread: threading.Thread | None = None
        self._debug_dump_atexit_registered = False
        self.reset()

    def _verbose_enabled(self) -> bool:
        return bool(getattr(self.cfg, "verbose", True))

    def _log(self, *args, **kwargs) -> None:
        _maybe_print(self._verbose_enabled(), *args, **kwargs)

    # ------------------------- helpers -------------------------

    @property
    def image_size_motion_planner(self) -> Tuple[int, int]:
        x_shape = getattr(self.motion_planner.cfg, "x_shape", None)
        if x_shape is not None and len(x_shape) >= 3:
            return (int(x_shape[-2]), int(x_shape[-1]))
        C = self.motion_planner.cfg.x_shape[-1]
        return (C, C)

    @property
    def image_size_dynamics_model(self) -> Tuple[int, int]:
        if self.dynamics_model is None:
            return (128, 128)
        sz = self.dynamics_model.cfg.image_size
        if isinstance(sz, (list, tuple, ListConfig)):
            return (int(sz[0]), int(sz[1]))
        return (int(sz), int(sz))


    def _compute_jacobian_from_rgb_tensor(
        self,
        rgb: Tensor,
        source_view_widths: list[int],
        view_keys: list[str] | None = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tuple[int, int], list[int]]:
        if self.dynamics_model is None:
            raise RuntimeError(
                "dynamics_model is not loaded; compute_jacobian not available"
            )

        resized_rgb, target_view_widths = self._resize_multiview_rgb(
            rgb, source_view_widths
        )
        num_views = len(target_view_widths)
        rgb_views = self._split_along_width(resized_rgb, target_view_widths)
        rgb_batch = rearrange(torch.stack(rgb_views, dim=1), "b v c h w -> (b v) c h w")

        # Per-view embedding ids must be built in the same [b0v0, b0v1, ..., b1v0, ...]
        # order the (b v) -> (b v) rearrange above produces.
        per_view_ids = self._resolve_view_ids(view_keys, num_views)
        if per_view_ids is not None:
            view_ids = per_view_ids.to(rgb_batch.device).repeat(rgb.shape[0])
        else:
            view_ids = None
        jacobian = self.dynamics_model.model.compute_jacobian(
            JacobianInputObservation(rgb=rgb_batch, view_ids=view_ids)
        )
        jacobian = jacobian[:, :, :2]
        jacobian = self._mask_jacobian(
            jacobian,
            view_keys=view_keys,
            num_views=num_views,
        )
        jacobian = rearrange(
            jacobian,
            "(b v) c s h w -> b v c s h w",
            b=rgb.shape[0],
            v=num_views,
        )
        jacobian = rearrange(jacobian, "b v c s h w -> b c s h (v w)")
        jacobian_flat = rearrange(jacobian, "b c s h w -> b (h w s) c")
        jacobian_pixel = rearrange(jacobian, "b c s h w -> b (h w) s c")
        target_size = (int(jacobian.shape[-2]), int(jacobian.shape[-1]))
        return (
            resized_rgb,
            jacobian_flat,
            jacobian_pixel,
            target_size,
            target_view_widths,
        )

    @property
    def context_frames(self) -> int:
        if self.cfg.context_frames is not None:
            return max(int(self.cfg.context_frames), 1)
        n = getattr(self.motion_planner, "n_context_frames", None) or getattr(
            self.motion_planner.cfg, "context_frames", 1
        )
        return max(int(n), 1)

    @property
    def is_joint(self) -> bool:
        cfg = self.motion_planner.cfg
        name = getattr(cfg, "name", None) or (
            cfg.get("name", "") if hasattr(cfg, "get") else ""
        )
        return name in (
            "dfot_motion_policy_joint",
            "wan_t2v",
            "wan_i2v",
        )

    def reset(self):
        n_ctx = self.context_frames
        self._queues = {"observation.images": deque(maxlen=n_ctx)}
        self.controller.reset()
        self._action_queue.clear()
        self._vis_queue.clear()
        self._next_dream_index = 0
        self._current_dream_index = 0
        self.reset_adaptive_controller_state()
        # Start a fresh dump run; do NOT clear the writer queue — in-flight items
        # already captured their (old-run) out_path and should finish flushing.
        self._reset_debug_dump_run_state_locked()

    def configure_runtime(
        self,
        *,
        motion_plan_scale: float | None = None,
        action_chunk_horizon: int | None = None,
        n_action_steps: int | None = None,
        verbose: bool | None = None,
        jacobian_vis_abs_threshold: float | None = None,
        debug_dump_enabled: bool | None = None,
        debug_dump_dir: str | None = None,
        debug_dump_model_name: str | None = None,
        debug_dump_task_name: str | None = None,
        debug_dump_new_run: bool | None = None,
        debug_dump_max_chunks: int | None = None,
        debug_dump_max_bytes: int | None = None,
        debug_dump_min_free_bytes: int | None = None,
        lang_guidance: float | None = None,
        hist_guidance: float | None = None,
        sample_steps: int | None = None,
        context_frames: int | None = None,
        control_view_keys: Any = UNSET,
        text_conditioning: Any = UNSET,
    ) -> dict[str, Any]:
        if control_view_keys is not UNSET:
            # restrict the jacobian/IDM solve to a subset of views (pixel mask) while the
            # planner keeps dreaming over all of them — e.g. ["hand"] for wrist-only control.
            # None restores all-view control. Read per-infer in _resolve_control_view_indices,
            # which validates names against obs.view_keys at solve time.
            if control_view_keys is not None:
                if isinstance(control_view_keys, str):
                    control_view_keys = [control_view_keys]
                control_view_keys = [str(k) for k in control_view_keys]
                if not control_view_keys:
                    raise ValueError("control_view_keys must be None or a non-empty list")
            self.cfg.control_view_keys = control_view_keys
        if motion_plan_scale is not None:
            self.cfg.motion_plan_scale = float(motion_plan_scale)
        if action_chunk_horizon is not None:
            self.cfg.action_chunk_horizon = int(action_chunk_horizon)
        if n_action_steps is not None:
            self.cfg.n_action_steps = int(n_action_steps)
        if context_frames is not None:
            # Live context-window cap. context_frames is a pure runtime SLICE bound:
            # the property (context_frames, above) feeds `cond[:, -n_ctx:]` in the WAN
            # branch, which trims DOWN to the largest valid k*stride+1 and lets the
            # planner handle variable context length -- so no model reload is needed.
            # The client must still supply >= this many real frames before the first
            # plan or the slice just returns fewer; clamp >=1.
            self.cfg.context_frames = max(1, int(context_frames))
        if verbose is not None:
            self.cfg.verbose = bool(verbose)
        if jacobian_vis_abs_threshold is not None:
            self.cfg.jacobian_vis_abs_threshold = max(
                0.0,
                float(jacobian_vis_abs_threshold),
            )
        if debug_dump_dir is not None:
            self.cfg.debug_dump_dir = str(debug_dump_dir)
            self._reset_debug_dump_run_state_locked()
        if debug_dump_model_name is not None:
            new_model_name = str(debug_dump_model_name)
            if new_model_name != getattr(self.cfg, "debug_dump_model_name", None):
                self.cfg.debug_dump_model_name = new_model_name
                self._reset_debug_dump_run_state_locked()
        if debug_dump_task_name is not None:
            new_task_name = str(debug_dump_task_name)
            if new_task_name != getattr(self.cfg, "debug_dump_task_name", None):
                self.cfg.debug_dump_task_name = new_task_name
                self._reset_debug_dump_run_state_locked()
        if debug_dump_max_chunks is not None:
            self.cfg.debug_dump_max_chunks = max(0, int(debug_dump_max_chunks))
        if debug_dump_max_bytes is not None:
            self.cfg.debug_dump_max_bytes = max(0, int(debug_dump_max_bytes))
        if debug_dump_min_free_bytes is not None:
            self.cfg.debug_dump_min_free_bytes = max(
                0,
                int(debug_dump_min_free_bytes),
            )
        if debug_dump_enabled is not None:
            self.cfg.debug_dump_enabled = bool(debug_dump_enabled)
            if not self.cfg.debug_dump_enabled:
                self._reset_debug_dump_run_state_locked()
        if debug_dump_new_run:
            self._reset_debug_dump_run_state_locked()
        # WAN CFG-style guidance scales live as plain attributes on the inner
        # WAN algo and are read every sampling pass, so we can mutate them
        # in-place. WanAllTrackerPipeline wraps the algo at `_model`;
        # plain WanTextToVideo (no pipeline) holds it directly.
        guidance_target = getattr(
            self.motion_planner, "_model", self.motion_planner
        )
        if lang_guidance is not None and hasattr(guidance_target, "lang_guidance"):
            guidance_target.lang_guidance = max(0.0, float(lang_guidance))
        if hist_guidance is not None and hasattr(guidance_target, "hist_guidance"):
            guidance_target.hist_guidance = max(0.0, float(hist_guidance))
        if sample_steps is not None and hasattr(guidance_target, "sample_steps"):
            # denoising steps are read per generate call -> live latency/quality knob
            guidance_target.sample_steps = max(1, int(sample_steps))
        if text_conditioning is not UNSET:
            if text_conditioning is not None and not isinstance(
                text_conditioning, (str, list)
            ):
                raise TypeError(
                    "text_conditioning must be None, a prompt string, or a list of prompts"
                )
            self.cfg.text_conditioning = text_conditioning
            if debug_dump_task_name is None:
                inferred_task = self._debug_dump_label_from_value(
                    text_conditioning,
                    fallback="task_unset",
                )
                if inferred_task != getattr(self.cfg, "debug_dump_task_name", None):
                    self.cfg.debug_dump_task_name = inferred_task
                    self._reset_debug_dump_run_state_locked()
        self.cfg.n_action_steps = min(
            int(self.cfg.n_action_steps),
            int(self.cfg.action_chunk_horizon),
        )
        return {
            "motion_plan_scale": float(self.cfg.motion_plan_scale),
            "control_view_keys": (
                list(self.cfg.control_view_keys)
                if self.cfg.control_view_keys is not None
                else None
            ),
            "action_chunk_horizon": int(self.cfg.action_chunk_horizon),
            "n_action_steps": int(self.cfg.n_action_steps),
            "verbose": bool(self.cfg.verbose),
            "jacobian_vis_abs_threshold": float(
                self.cfg.jacobian_vis_abs_threshold
            ),
            "debug_dump_enabled": bool(self.cfg.debug_dump_enabled),
            "debug_dump_dir": (
                str(self.cfg.debug_dump_dir)
                if self.cfg.debug_dump_dir is not None
                else None
            ),
            "debug_dump_model_name": getattr(
                self.cfg,
                "debug_dump_model_name",
                None,
            ),
            "debug_dump_task_name": getattr(
                self.cfg,
                "debug_dump_task_name",
                None,
            ),
            "debug_dump_run_dir": (
                None if self._debug_dump_run_dir is None else str(self._debug_dump_run_dir)
            ),
            "debug_dump_max_chunks": int(self.cfg.debug_dump_max_chunks),
            "debug_dump_max_bytes": int(self.cfg.debug_dump_max_bytes),
            "debug_dump_min_free_bytes": int(self.cfg.debug_dump_min_free_bytes),
            "sample_steps": int(getattr(guidance_target, "sample_steps", 0) or 0),
            "context_frames": int(self.context_frames),
            "lang_guidance": float(
                getattr(guidance_target, "lang_guidance", 0.0) or 0.0
            ),
            "hist_guidance": float(
                getattr(guidance_target, "hist_guidance", 0.0) or 0.0
            ),
            "text_conditioning": self.cfg.text_conditioning,
        }

    def warmup_obs(self, obs: PolicyObservation) -> None:
        """Feed one observation into the context queue without running the planner.

        Called by the server when a client sends ``run_policy=False``, so the
        queue gets the observation but no plan/action is computed.
        """
        im = self._resize(obs.rgb, self.image_size_motion_planner)
        self._queues["observation.images"].append(im)

    # ------------------------- core primitives -------------------------

    def _debug_joint_planner_multiview_metadata(
        self,
        *,
        phase: str,
        obs: PolicyObservation,
        planner_view_widths: list[int],
        context_rgb_shape: tuple[int, ...],
        record: dict[str, Any] | None = None,
    ) -> None:
        """Optional subclass hook for debugging multiview planner metadata."""
        return None

    def _compute_plan_joint(
        self,
        obs: PolicyObservation,
        cond: Tensor,
    ) -> Tuple[Tensor, dict[str, Any] | None]:
        n_ctx = self.context_frames
        if hasattr(self.motion_planner, "generate_policy_chunk"):
            # Pass the real queue through. When shorter than n_ctx the slice
            # just returns all available frames; the planner handles variable
            # context length.
            context_rgb = cond[:, -n_ctx:]
            # WAN's VAE has temporal stride S (typically 4), so only pixel
            # counts of the form k*S+1 encode cleanly into integer latent
            # frames. Trim DOWN to the largest valid k*S+1 by dropping the
            # OLDEST frames -- NEVER front-pad by duplicating the first
            # frame, which tells the model that the early timesteps were
            # static and silences motion at session start (especially bad
            # for short-context recipes trained on a single context latent).
            vae_stride_attr = getattr(
                getattr(self.motion_planner, "_model", None),
                "vae_stride",
                None,
            )
            wan_temporal_stride = (
                int(vae_stride_attr[0]) if vae_stride_attr is not None else 4
            )
            T_ctx = context_rgb.shape[1]
            k_max = max(0, (T_ctx - 1) // wan_temporal_stride)
            valid_T = k_max * wan_temporal_stride + 1
            if valid_T < T_ctx:
                context_rgb = context_rgb[:, -valid_T:]
            horizon = self.cfg.action_chunk_horizon
            planner_view_widths = self._planner_view_widths(
                obs,
                int(context_rgb.shape[-1]),
            )
            text_cond = self._planner_text_conditioning()
            self._debug_joint_planner_multiview_metadata(
                phase="before_generate",
                obs=obs,
                planner_view_widths=planner_view_widths,
                context_rgb_shape=tuple(context_rgb.shape),
            )

            xs, record = self.motion_planner.generate_policy_chunk(
                context_rgb=context_rgb,
                horizon=horizon,
                include_boundary_step=True,
                view_keys=obs.view_keys,
                view_widths=planner_view_widths,
                text=text_cond,
            )
            self._debug_joint_planner_multiview_metadata(
                phase="after_generate",
                obs=obs,
                planner_view_widths=planner_view_widths,
                context_rgb_shape=tuple(context_rgb.shape),
                record=record,
            )

            return xs.to(cond.device), record

        warnings.warn("Using context frames from motion policy", UserWarning)

        H, W = self.image_size_motion_planner
        # Pass the real queue through. Short queues return all available frames.
        context_rgb = cond[:, -n_ctx:]
        # Use the actual (possibly-short) context length, not the target n_ctx.
        n_ctx_tokens = int(context_rgb.shape[1])

        context_flow = (
            torch.zeros(
                cond.shape[0],
                context_rgb.shape[1],
                2,
                H,
                W,
                device=cond.device,
                dtype=cond.dtype,
            )
            * 0.00
        )

        context = torch.cat([context_rgb, context_flow], dim=2)

        horizon = self.cfg.action_chunk_horizon

        length = n_ctx_tokens + horizon

        context_mask = torch.zeros(
            cond.shape[0], length, dtype=torch.long, device=cond.device
        )
        context_mask[:, :n_ctx_tokens] = 1
        pad_len = length - n_ctx_tokens
        pad = torch.randn(
            cond.shape[0], pad_len, 5, H, W, device=cond.device, dtype=cond.dtype
        )
        full_context = torch.cat(
            [self.motion_planner._normalize_x(context), pad], dim=1
        )

        logger.debug(
            "n_ctx_tokens=%s horizon=%s length=%s context.shape=%s "
            "full_context.shape=%s pad.shape=%s",
            n_ctx_tokens,
            horizon,
            length,
            tuple(context.shape),
            tuple(full_context.shape),
            tuple(pad.shape),
        )

        # Sliding-window path: when the desired length exceeds the model's
        # max_tokens (positional-embedding limit), generate the future in
        # chunks, sliding the context forward each time. Needed e.g. for
        # action_chunk_horizon > max_tokens - n_ctx_tokens.
        max_tokens = int(getattr(self.motion_planner, "max_tokens", length))
        if length > max_tokens:
            normalized_ctx = self.motion_planner._normalize_x(context)  # (B, n_ctx, 5, H, W)
            chunk_horizon = max(1, max_tokens - n_ctx_tokens)
            futures: list[Tensor] = []
            curr_ctx = normalized_ctx  # (B, n_ctx, 5, H, W)
            B = cond.shape[0]
            generated = 0
            while generated < horizon:
                cur_n = int(curr_ctx.shape[1])
                cur_pad_len = max_tokens - cur_n
                cur_pad = torch.randn(
                    B, cur_pad_len, 5, H, W,
                    device=cond.device, dtype=cond.dtype,
                )
                cur_full = torch.cat([curr_ctx, cur_pad], dim=1)
                cur_mask = torch.zeros(
                    B, max_tokens, dtype=torch.long, device=cond.device
                )
                cur_mask[:, :cur_n] = 1
                chunk_xs, _ = self.motion_planner._sample_sequence(
                    batch_size=B,
                    length=max_tokens,
                    context=cur_full,
                    context_mask=cur_mask,
                )
                # First cur_n tokens are the context we passed in; rest are new.
                new_futures = chunk_xs[:, cur_n:]  # (B, max_tokens-cur_n, 5, H, W)
                futures.append(new_futures)
                generated += int(new_futures.shape[1])
                # Slide context: keep the most recent n_ctx_tokens tokens from
                # the chunk to act as context for the next pass.
                curr_ctx = chunk_xs[:, -n_ctx_tokens:]
            all_futures = torch.cat(futures, dim=1)[:, :horizon]
            xs_norm = torch.cat([normalized_ctx, all_futures], dim=1)
            xs = self.motion_planner._unnormalize_x(xs_norm)
            return xs, None

        xs, record = self.motion_planner._sample_sequence(
            batch_size=cond.shape[0],
            length=length,
            context=full_context,
            context_mask=context_mask,
        )
        xs = self.motion_planner._unnormalize_x(xs)
        return xs, record

    def _mask_jacobian(
        self,
        jac: Tensor,
        *,
        view_keys: list[str] | None = None,
        num_views: int | None = None,
    ) -> Tensor:
        """Override in subclasses to zero out action channels. jac shape: [B, C, S, H, W] (b c s h w), C = action dim."""
        return jac

    def _preprocess_solve_inputs(
        self,
        J: Tensor,
        y: Tensor,
        weights: Tensor | None,
        *,
        path_kind: str,
        target_view_widths: list[int] | None = None,
        track_xs: Tensor | None = None,
    ) -> Tuple[Tensor, Tensor, Tensor | None]:
        """Hook: transform (J, y, weights) just before the least-squares solve.
        path_kind is "flow" or "track". Subclasses can override to implement
        e.g. per-view flow normalization. Default: pass-through."""
        return J, y, weights

    def compute_jacobian(self, obs: PolicyObservation) -> Tensor:
        source_view_widths = self._source_view_widths_for_obs(
            obs, int(obs.rgb.shape[-2])
        )
        rgb = torch.from_numpy(obs.rgb).permute(0, 3, 1, 2).to(self.device)
        _, jacobian_flat, _, _, _ = self._compute_jacobian_from_rgb_tensor(
            rgb,
            source_view_widths,
            view_keys=obs.view_keys,
        )
        return jacobian_flat


    def _enqueue_observation_images(self, obs: PolicyObservation) -> Tensor:
        """Append the latest observation once and return the full context queue.

        Queue behavior for chunked joint control:

            call k:   obs_t     -> enqueue -> [obs_t-12 ... obs_t]
                      plan/pop  -> action_t -> env.step -> obs_t+1

            call k+1: obs_t+1   -> enqueue -> [obs_t-11 ... obs_t+1]
                      pop only  -> action_t+1 -> env.step -> obs_t+2

        So even while reusing a dreamed chunk, the context still advances
        serially with each real observation returned by the runner.
        """
        im = self._resize(obs.rgb, self.image_size_motion_planner)
        self._queues = populate_queues(self._queues, {"observation.images": im})
        return torch.stack(list(self._queues["observation.images"]), dim=1)

    # ------------------------- policy -------------------------

    @torch.no_grad()
    def predict_action(self, obs: PolicyObservation) -> PolicyOutput:
        if not self.is_joint:
            raise RuntimeError(
                "MotionPolicy needs a joint planner (dfot_motion_policy_joint, wan_t2v or wan_i2v)"
            )
        return self._predict_action_joint(obs)

    def get_final_action(self, du: Tensor) -> Tensor:
        """Return the action to execute and visualize. Subclasses (e.g. gripper gating) may override to transform du."""
        return du


    def _split_joint_plan_output(
        self,
        plan_output: Any,
    ) -> Tuple[Tensor, dict[str, Any] | None]:
        if isinstance(plan_output, tuple):
            return plan_output
        return plan_output, None


    def _append_context_rgb_to_queue(self, context_rgb: np.ndarray) -> Tensor:
        """Append uploaded frames to the legacy image queue and return the queue."""
        context = self._resize_context_rgb(context_rgb)
        for frame_idx in range(context.shape[1]):
            self._queues["observation.images"].append(context[:, frame_idx])
        return torch.stack(list(self._queues["observation.images"]), dim=1)

    def _plan_joint_action_chunk_raw(
        self,
        obs: PolicyObservation,
        cond: Tensor,
        *,
        execute_horizon: int | None = None,
        queue_adaptive_feedback: bool = False,
    ) -> tuple[Tensor, list[Dict[str, Any]], dict[str, Any]]:
        """Plan and solve a joint-policy action chunk without touching action_queue."""
        plan_output = self._compute_plan_joint(obs, cond)
        xs, record = self._split_joint_plan_output(plan_output)
        planner_sampling_path = None
        text_conditioning = None
        text_conditioning_enabled = None
        if isinstance(record, dict):
            planner_sampling_path = record.get("planner_sampling_path")
            text_conditioning = record.get("text_conditioning")
            if "text_conditioning_enabled" in record:
                text_conditioning_enabled = bool(record["text_conditioning_enabled"])

        runtime_controller = self._runtime_controller_params()
        n_ctx_tokens = int(
            record["context_len"]
            if isinstance(record, dict) and "context_len" in record
            else self.context_frames
        )

        rgb_future = xs[:, n_ctx_tokens:, :3]
        flow_future = xs[:, n_ctx_tokens:, 3:5] * self.cfg.motion_plan_scale
        # The planner crops view-padding off the dream (rgb_future is now the valid width); align the
        # padded context `cond` to it so context+dream concatenations downstream match. No-op when
        # there's no pad (cond and dream already share a width).
        if int(cond.shape[-1]) != int(rgb_future.shape[-1]):
            _vw = int(rgb_future.shape[-1])
            cond = (cond[..., :_vw] if self._view_pad_position == "right"
                    else cond[..., int(cond.shape[-1]) - _vw:])
        motion_tracks = None if record is None else record.get("motion_tracks")
        track_source_rgb = None if record is None else record.get("track_source_rgb")
        track_target_rgb = None if record is None else record.get("track_target_rgb")
        max_exec = (
            int(execute_horizon)
            if execute_horizon is not None
            else int(self.cfg.n_action_steps)
        )
        max_exec = max(max_exec, 0)

        if motion_tracks is not None and motion_tracks["disp"].shape[1] > 0:
            available_track_steps = int(motion_tracks["disp"].shape[1])
            available_source_steps = (
                int(track_source_rgb.shape[1])
                if isinstance(track_source_rgb, torch.Tensor)
                else int(rgb_future.shape[1])
            )
            available_target_steps = (
                int(track_target_rgb.shape[1])
                if isinstance(track_target_rgb, torch.Tensor)
                else int(rgb_future.shape[1])
            )
            n_exec = min(
                available_source_steps,
                available_target_steps,
                available_track_steps,
                max_exec,
            )
        else:
            n_exec = min(int(flow_future.shape[1]), max_exec)

        logger.debug(
            "n_exec=%s rgb_future.shape=%s flow_future.shape=%s",
            n_exec,
            tuple(rgb_future.shape),
            tuple(flow_future.shape),
        )

        if n_exec <= 0:
            action_dim = int(
                len(
                    getattr(
                        self,
                        "get_dynamics_normalization_metadata",
                        lambda: {},
                    )().get("action_abs_scale", [])
                )
                or 0
            )
            if action_dim <= 0:
                action_dim = int(getattr(self, "action_dim", 0) or 0)
            return (
                torch.zeros(cond.shape[0], 0, action_dim, device=self.device),
                [],
                {
                    "action_chunk_horizon": int(self.cfg.action_chunk_horizon),
                    "action_chunk_length": 0,
                    "context_frames_used": int(cond.shape[1]),
                    "planner_context_len": int(n_ctx_tokens),
                    "planner_sampling_path": planner_sampling_path,
                    "text_conditioning": text_conditioning,
                    "text_conditioning_enabled": text_conditioning_enabled,
                },
            )

        flow_source_rgb = torch.cat(
            [
                cond[:, -1:],
                rgb_future[:, : max(n_exec - 1, 0)],
            ],
            dim=1,
        )
        source_tensor = (
            track_source_rgb[:, :n_exec]
            if isinstance(track_source_rgb, torch.Tensor)
            else flow_source_rgb[:, :n_exec]
        )
        joint_source_view_widths = self._source_view_widths_for_obs(
            obs,
            int(source_tensor.shape[-1]),
        )
        planned_dream_index = self._next_dream_index
        if motion_tracks is not None and n_exec > 0:
            target_tensor = (
                track_target_rgb[:, :n_exec]
                if isinstance(track_target_rgb, torch.Tensor)
                else rgb_future[:, :n_exec]
            )
            if queue_adaptive_feedback:
                self._queue_adaptive_feedback_targets(
                    source_tensor,
                    motion_tracks,
                    num_steps=n_exec,
                    view_keys=obs.view_keys,
                    view_widths=joint_source_view_widths,
                    dream_index=planned_dream_index,
                )
            actions, vis_frames = self._track_rgb_chunk_to_actions(
                obs,
                source_tensor,
                motion_tracks,
                joint_source_view_widths,
                target_rgb=target_tensor,
                lam_override=float(runtime_controller["lam_runtime"]),
            )
        else:
            actions, vis_frames = self._flow_rgb_chunk_to_actions(
                obs,
                flow_source_rgb[:, :n_exec],
                rgb_future[:, :n_exec],
                flow_future[:, :n_exec],
                joint_source_view_widths,
                lam_override=float(runtime_controller["lam_runtime"]),
            )

        for t, frame in enumerate(vis_frames):
            frame["context_rgb"] = cond
            frame["is_boundary_source_frame"] = bool(t == 0)
            frame["source_frame_role"] = "boundary" if t == 0 else "dream"
            frame["target_frame_role"] = "dream"

        info = {
            "action_chunk_horizon": int(self.cfg.action_chunk_horizon),
            "action_chunk_length": int(actions.shape[1]),
            "context_frames_used": int(cond.shape[1]),
            "planner_context_len": int(n_ctx_tokens),
            "control_view_keys": self.cfg.control_view_keys,
            "planner_sampling_path": planner_sampling_path,
            "text_conditioning": text_conditioning,
            "text_conditioning_enabled": text_conditioning_enabled,
            "chunk_story_index": int(planned_dream_index),
            "dream_rollout": self._build_dream_rollout_payload(
                dream_index=planned_dream_index,
                context_rgb=cond[:, -n_ctx_tokens:],
                future_rgb=rgb_future,
                exec_horizon=n_exec,
                planner_context_len=n_ctx_tokens,
                planner_sampling_path=planner_sampling_path,
                text_conditioning=text_conditioning,
                text_conditioning_enabled=text_conditioning_enabled,
            ),
        }
        return actions, vis_frames, info


    def _finalize_action_chunk(
        self,
        obs: PolicyObservation,
        actions: Tensor,
    ) -> tuple[Tensor, dict[str, Any]]:
        runtime_controller = self._runtime_controller_params()
        du_pre_clip = self._apply_runtime_action_scaling(actions, runtime_controller)
        du = du_pre_clip.clamp(
            -self.cfg.controller.clip_du, self.cfg.controller.clip_du
        )
        final_steps = [self.get_final_action(du[:, t]) for t in range(du.shape[1])]
        if final_steps:
            du_final = torch.stack(final_steps, dim=1)
        else:
            du_final = du
        action_debug = self._build_action_debug_info(du_pre_clip, du, du_final)
        policy_debug = self._collect_policy_debug_info(action_debug)
        self._build_action_feedback_payload(obs, action_debug)
        return du_final, policy_debug


    @torch.no_grad()
    def predict_action_chunk(
        self,
        obs: PolicyObservation,
        *,
        context_rgb: np.ndarray | None = None,
        execute_horizon: int | None = None,
        context_update_mode: str = "replace",
    ) -> PolicyOutput:
        """Return a whole executable action chunk for client-owned context mode."""
        if not self.is_joint:
            raise RuntimeError("predict_action_chunk is only supported for joint policies")
        context_update_mode = str(context_update_mode or "replace").lower()
        if context_update_mode not in {"replace", "append"}:
            raise ValueError(
                "context_update_mode must be 'replace' or 'append', "
                f"got {context_update_mode!r}"
            )
        if context_update_mode == "append":
            cond = (
                self._append_context_rgb_to_queue(context_rgb)
                if context_rgb is not None
                else self._enqueue_observation_images(obs)
            )
        else:
            cond = (
                self._resize_context_rgb(context_rgb)
                if context_rgb is not None
                else self._enqueue_observation_images(obs)
            )
        if self.dynamics_model is None:
            self._compute_plan_joint(obs, cond)
            return PolicyOutput(
                action=np.zeros((cond.shape[0], 0, 0), dtype=np.float32),
                info={
                    "action_chunk_length": 0,
                    "context_update_mode": context_update_mode,
                    "queue_len": len(self._queues.get("observation.images", [])),
                    "queue_max": int(
                        self._queues.get("observation.images", deque()).maxlen or 0
                    ),
                },
            )

        actions, vis_frames, info = self._plan_joint_action_chunk_raw(
            obs,
            cond,
            execute_horizon=execute_horizon,
            queue_adaptive_feedback=False,
        )
        actions_final, policy_debug = self._finalize_action_chunk(obs, actions)
        self._current_dream_index = int(info.get("chunk_story_index", 0))
        self._next_dream_index += 1

        policy_vis = None
        desired_flow_numpy = None
        desired_source_rgb_numpy = None
        track_stats = None
        control_track_stats = None
        outlier_stats = None
        if vis_frames:
            first_frame = vis_frames[0]
            track_stats = first_frame.get("track_stats")
            control_track_stats = first_frame.get("control_track_stats")
            outlier_stats = first_frame.get("outlier_stats")
            flow_t = first_frame.get("flow")
            if flow_t is not None:
                try:
                    f = flow_t.detach()
                    if f.ndim == 4:
                        f = f[0]
                    desired_flow_numpy = f.cpu().float().numpy()
                except Exception:
                    desired_flow_numpy = None
            src_rgb = first_frame.get("rgb")
            if src_rgb is not None:
                try:
                    s = src_rgb.detach()
                    if s.ndim == 4:
                        s = s[0]
                    desired_source_rgb_numpy = s.cpu().float().numpy()
                except Exception:
                    desired_source_rgb_numpy = None
            if obs.rgb_vis is not None:
                policy_vis = self._make_policy_vis_joint(
                    obs,
                    vis_frames,
                    dream_index=self._current_dream_index,
                    action=None,
                    action_debug=cast(
                        dict[str, Any] | None,
                        policy_debug.get("action_debug"),
                    ),
                    gripper_debug=cast(
                        dict[str, Any] | None,
                        policy_debug.get("gripper_debug"),
                    ),
        )
        jacobian_abs_stats = self._jacobian_abs_stats_for_vis_frames(vis_frames)
        debug_dump_path = self._dump_policy_chunk_trajectory(
            kind=f"plan_chunk_{context_update_mode}",
            obs=obs,
            actions_raw=actions,
            actions_final=actions_final,
            action_debug=cast(
                dict[str, Any] | None,
                policy_debug.get("action_debug"),
            ),
            vis_frames=vis_frames,
            context_rgb=cond,
            info={
                **info,
                "context_update_mode": context_update_mode,
                "jacobian_abs_stats": jacobian_abs_stats,
            },
        )

        info.update(
            {
                "context_update_mode": context_update_mode,
                "queue_len": len(self._queues.get("observation.images", [])),
                "queue_max": int(
                    self._queues.get("observation.images", deque()).maxlen or 0
                ),
                "track_stats": track_stats,
                "control_track_stats": control_track_stats,
                "outlier_stats": outlier_stats,
                "jacobian_abs_stats": jacobian_abs_stats,
                "policy_vis": policy_vis,
                "desired_flow": desired_flow_numpy,
                "desired_source_rgb": desired_source_rgb_numpy,
                "chunk_story_vis_frames": vis_frames,
                "chunk_story_context_rgb": cond.detach().cpu(),
                "chunk_story_dream_vis": policy_vis,
                "chunk_story_exec_horizon": int(actions_final.shape[1]),
                "debug_dump_path": debug_dump_path,
            }
        )
        info.update(policy_debug)
        adaptive_debug = self._adaptive_debug_info()
        if adaptive_debug is not None:
            info["adaptive_controller"] = adaptive_debug
        return PolicyOutput(
            action=actions_final.cpu().numpy(),
            info=info,
        )

    def _predict_action_joint(self, obs: PolicyObservation) -> PolicyOutput:
        cond = self._enqueue_observation_images(obs)
        chunk_story_context_rgb = None
        chunk_story_dream_vis = None
        chunk_story_exec_horizon = None
        chunk_story_index = None
        dream_rollout = None
        planner_sampling_path = None
        text_conditioning = None
        text_conditioning_enabled = None
        debug_dump_path = None
        if len(self._action_queue) == 0:
            plan_output = self._compute_plan_joint(obs, cond)
            xs, record = self._split_joint_plan_output(plan_output)
            if isinstance(record, dict):
                planner_sampling_path = record.get("planner_sampling_path")
                text_conditioning = record.get("text_conditioning")
                if "text_conditioning_enabled" in record:
                    text_conditioning_enabled = bool(
                        record["text_conditioning_enabled"]
                    )
            context_rgb_for_vis = cond
            planned_dream_index = self._next_dream_index
            runtime_controller = self._runtime_controller_params()

            # Use the planner-reported context length (= number of pixel
            # frames actually fed to the WAN VAE). Falls back to the
            # configured budget for planners that don't advertise it.
            n_ctx_tokens = int(
                record["context_len"]
                if isinstance(record, dict) and "context_len" in record
                else self.context_frames
            )

            rgb_future = xs[:, n_ctx_tokens:, :3]
            flow_future = xs[:, n_ctx_tokens:, 3:5] * self.cfg.motion_plan_scale
            motion_tracks = None if record is None else record.get("motion_tracks")
            track_source_rgb = (
                None if record is None else record.get("track_source_rgb")
            )
            track_target_rgb = (
                None if record is None else record.get("track_target_rgb")
            )
            if motion_tracks is not None and motion_tracks["disp"].shape[1] > 0:
                available_track_steps = motion_tracks["disp"].shape[1]
                available_source_steps = (
                    track_source_rgb.shape[1]
                    if isinstance(track_source_rgb, torch.Tensor)
                    else rgb_future.shape[1]
                )
                available_target_steps = (
                    track_target_rgb.shape[1]
                    if isinstance(track_target_rgb, torch.Tensor)
                    else rgb_future.shape[1]
                )
                n_exec = min(
                    available_source_steps,
                    available_target_steps,
                    available_track_steps,
                    self.cfg.n_action_steps,
                )
            else:
                n_exec = min(
                    flow_future.shape[1],
                    self.cfg.n_action_steps,
                )

            logger.debug(
                "n_exec=%s rgb_future.shape=%s flow_future.shape=%s",
                n_exec,
                tuple(rgb_future.shape),
                tuple(flow_future.shape),
            )

            # Cross-embodiment planners pad the context canvas (e.g. 576) wider than the real views;
            # the generated dream (rgb_future) is cropped back to the valid view width.
            # Crop the context to match before concatenating (no-op when widths already match).
            _valid_w = int(rgb_future.shape[-1])
            flow_source_rgb = torch.cat(
                [
                    context_rgb_for_vis[:, -1:, ..., :_valid_w],
                    rgb_future[:, : max(n_exec - 1, 0)],
                ],
                dim=1,
            )
            source_tensor = (
                track_source_rgb[:, :n_exec]
                if isinstance(track_source_rgb, torch.Tensor)
                else flow_source_rgb[:, :n_exec]
            )
            joint_source_view_widths = self._source_view_widths_for_obs(
                obs,
                int(source_tensor.shape[-1]),
            )
            if motion_tracks is not None and n_exec > 0:
                target_tensor = (
                    track_target_rgb[:, :n_exec]
                    if isinstance(track_target_rgb, torch.Tensor)
                    else rgb_future[:, :n_exec]
                )
                self._queue_adaptive_feedback_targets(
                    source_tensor,
                    motion_tracks,
                    num_steps=n_exec,
                    view_keys=obs.view_keys,
                    view_widths=joint_source_view_widths,
                    dream_index=planned_dream_index,
                )
                actions, vis_frames = self._track_rgb_chunk_to_actions(
                    obs,
                    source_tensor,
                    motion_tracks,
                    joint_source_view_widths,
                    target_rgb=target_tensor,
                    lam_override=float(runtime_controller["lam_runtime"]),
                )
            else:
                actions, vis_frames = self._flow_rgb_chunk_to_actions(
                    obs,
                    flow_source_rgb[:, :n_exec],
                    rgb_future[:, :n_exec],
                    flow_future[:, :n_exec],
                    joint_source_view_widths,
                    lam_override=float(runtime_controller["lam_runtime"]),
                )
            if obs.rgb_vis is not None and vis_frames:
                chunk_story_context_rgb = context_rgb_for_vis.detach().cpu()
                chunk_story_dream_vis = self._make_policy_vis_joint(
                    obs,
                    vis_frames,
                    dream_index=planned_dream_index,
                    action=None,
                )
                chunk_story_exec_horizon = int(actions.shape[1])
                chunk_story_index = int(planned_dream_index)
            dream_rollout = self._build_dream_rollout_payload(
                dream_index=planned_dream_index,
                context_rgb=context_rgb_for_vis[:, -n_ctx_tokens:],
                future_rgb=rgb_future,
                exec_horizon=n_exec,
                planner_context_len=n_ctx_tokens,
                planner_sampling_path=planner_sampling_path,
                text_conditioning=text_conditioning,
                text_conditioning_enabled=text_conditioning_enabled,
            )
            # Mechanism B trajectory dump (the rich rgb + q_robot + per-frame
            # jacobian + tracks recorder). The chunked API path
            # (predict_action_chunk) already calls _dump_policy_chunk_trajectory
            # at its replan boundary; mirror that here so single-step clients
            # using predict_action also produce per-replan npz dumps. No-ops if
            # cfg.debug_dump_enabled is False.
            debug_dump_path = self._dump_policy_chunk_trajectory(
                kind="plan_step",
                obs=obs,
                actions_raw=actions,
                actions_final=None,
                action_debug=None,
                vis_frames=vis_frames,
                context_rgb=context_rgb_for_vis,
                info={
                    "context_update_mode": "step",
                    "planner_sampling_path": planner_sampling_path,
                    "text_conditioning": text_conditioning,
                    "text_conditioning_enabled": text_conditioning_enabled,
                    "chunk_story_index": int(planned_dream_index)
                    if planned_dream_index is not None
                    else 0,
                    "n_exec": int(n_exec),
                },
            )
            self._current_dream_index = planned_dream_index
            self._next_dream_index += 1
            for t in range(actions.shape[1]):
                self._action_queue.append(actions[:, t])
            for t, frame in enumerate(vis_frames):
                frame["context_rgb"] = context_rgb_for_vis
                frame["is_boundary_source_frame"] = bool(t == 0)
                frame["source_frame_role"] = "boundary" if t == 0 else "dream"
                frame["target_frame_role"] = "dream"
                self._vis_queue.append(frame)

        du = self._action_queue.popleft()
        runtime_controller = self._runtime_controller_params()
        du_pre_clip = self._apply_runtime_action_scaling(du, runtime_controller)
        du = du_pre_clip.clamp(
            -self.cfg.controller.clip_du, self.cfg.controller.clip_du
        )
        # Subclasses (e.g. gripper gating) can transform the action; use final action for vis and return.
        du_final = self.get_final_action(du)
        action_debug = self._build_action_debug_info(du_pre_clip, du, du_final)
        policy_debug = self._collect_policy_debug_info(action_debug)
        self._build_action_feedback_payload(obs, action_debug)

        policy_vis = None
        track_stats = None
        control_track_stats = None
        outlier_stats = None
        desired_flow_numpy = None
        desired_source_rgb_numpy = None
        frame = None
        if len(self._vis_queue) > 0 and obs.rgb_vis is not None:
            frame = self._vis_queue.popleft()
            track_stats = frame.get("track_stats")
            control_track_stats = frame.get("control_track_stats")
            outlier_stats = frame.get("outlier_stats")
            # Surface the predicted flow + paired source frame so the viewer
            # can render it next to an achieved-flow estimate. Shape: [2,H,W]
            # or [H,W,2] depending on path (flow vs track). Numpy + CPU.
            flow_t = frame.get("flow")
            if flow_t is not None:
                try:
                    f = flow_t.detach()
                    if f.ndim == 4:  # [B, 2, H, W] or [B, H, W, 2]
                        f = f[0]
                    desired_flow_numpy = f.cpu().float().numpy()
                except Exception:
                    desired_flow_numpy = None
            src_rgb = frame.get("rgb")
            if src_rgb is not None:
                try:
                    s = src_rgb.detach()
                    if s.ndim == 4:
                        s = s[0]
                    desired_source_rgb_numpy = s.cpu().float().numpy()
                except Exception:
                    desired_source_rgb_numpy = None
            policy_vis = self._make_policy_vis_joint(
                obs,
                [frame],
                dream_index=self._current_dream_index,
                action=du_final.cpu().numpy(),
                action_debug=cast(
                    dict[str, Any] | None, policy_debug.get("action_debug")
                ),
                gripper_debug=cast(
                    dict[str, Any] | None, policy_debug.get("gripper_debug")
                ),
            )

        info = {
            "action_chunk_remaining": len(self._action_queue),
            "control_view_keys": self.cfg.control_view_keys,
            "planner_sampling_path": planner_sampling_path,
            "text_conditioning": text_conditioning,
            "text_conditioning_enabled": text_conditioning_enabled,
            "track_stats": track_stats,
            "control_track_stats": control_track_stats,
            "outlier_stats": outlier_stats,
            "jacobian_abs_stats": self._jacobian_abs_stats_for_vis_frames(
                [frame] if frame is not None else None
            ),
            "policy_vis": policy_vis,
            "desired_flow": desired_flow_numpy,
            "desired_source_rgb": desired_source_rgb_numpy,
            "chunk_story_context_rgb": chunk_story_context_rgb,
            "chunk_story_dream_vis": chunk_story_dream_vis,
            "chunk_story_exec_horizon": chunk_story_exec_horizon,
            "chunk_story_index": chunk_story_index,
            "dream_rollout": dream_rollout,
            "debug_dump_path": debug_dump_path,
        }
        # When --save-artifacts is on, expose raw tensors for paper-figure
        # replay. Joint path version: includes dream RGB + tracks + flow.
        if getattr(self.cfg, "save_artifacts", False):
            ra = {
                "du_pre_clip": du_pre_clip.detach().cpu().numpy(),
                "du_final": du_final.detach().cpu().numpy(),
            }
            # Per-step "frame" dict from vis_queue holds tracks/jacobian/flow
            try:
                if 'frame' in dir() and isinstance(frame, dict):
                    for k in ("rgb", "flow", "jacobian", "curr_track", "trgt_track",
                              "tracks_curr", "tracks_target",
                              "control_track", "control_visible",
                              "context_rgb"):
                        if k in frame:
                            v = frame[k]
                            if isinstance(v, torch.Tensor):
                                v = v.detach().cpu().numpy()
                            ra[k] = v
            except Exception:
                pass
            if desired_flow_numpy is not None:
                ra["desired_flow"] = desired_flow_numpy
            if desired_source_rgb_numpy is not None:
                ra["desired_source_rgb"] = desired_source_rgb_numpy
            if chunk_story_dream_vis is not None:
                ra["chunk_dream_vis"] = (
                    chunk_story_dream_vis.detach().cpu().numpy()
                    if isinstance(chunk_story_dream_vis, torch.Tensor)
                    else np.asarray(chunk_story_dream_vis)
                )
            if chunk_story_context_rgb is not None:
                ra["chunk_context_rgb"] = (
                    chunk_story_context_rgb.detach().cpu().numpy()
                    if isinstance(chunk_story_context_rgb, torch.Tensor)
                    else np.asarray(chunk_story_context_rgb)
                )
            info["raw_artifacts"] = ra
        info.update(policy_debug)
        adaptive_debug = self._adaptive_debug_info()
        if adaptive_debug is not None:
            info["adaptive_controller"] = adaptive_debug
        return PolicyOutput(
            action=du_final.cpu().numpy(),
            info=info,
        )

    def _flow_rgb_chunk_to_actions(
        self,
        obs: PolicyObservation,
        source_rgb: Tensor,
        target_rgb: Tensor,
        flow: Tensor,
        source_view_widths: list[int],
        lam_override: float | None = None,
    ) -> Tuple[Tensor, list[Dict[str, Any]]]:
        """Compute actions from RGB+flow chunk. Returns (actions, vis_frames).
        vis_frames: list of dicts per timestep with rgb, flow, jacobian, curr_track, trgt_track.
        """
        B, T, C, H, W = target_rgb.shape
        if self.dynamics_model is None:
            return torch.zeros(B, T, C, device=target_rgb.device), []
        actions = []
        vis_frames: list[Dict[str, Any]] = []
        for t in range(T):
            source_rgb_t, J, _, target_size, target_view_widths = (
                self._compute_jacobian_from_rgb_tensor(
                    source_rgb[:, t].to(self.device),
                    source_view_widths,
                    view_keys=obs.view_keys,
                )
            )
            flow_rs = self._resize_multiview_flow(
                flow[:, t],
                source_view_widths,
                target_view_widths,
            )
            flow_flat = rearrange(flow_rs, "b c h w -> b (h w) c")
            curr = alltracker.gridcloud2d(
                B,
                target_size[0],
                target_size[1],
                norm=False,
                device=flow.device,
            )
            trgt = curr + flow_flat

            y = rearrange(flow_rs, "b c h w -> b (h w c)")
            control_mask = self._control_motion_mask(
                obs,
                target_size[0],
                target_view_widths,
                device=y.device,
                dtype=y.dtype,
            )
            weights_solve = control_mask.unsqueeze(0).expand(y.shape[0], -1)
            J_s, y_s, weights_solve = self._preprocess_solve_inputs(
                J, y, weights_solve,
                path_kind="flow",
                target_view_widths=target_view_widths,
            )
            du, _ = self.controller.solve(
                J_s,
                y_s,
                weights=weights_solve,
                lam_override=lam_override,
            )
            actions.append(du)
            vis_frames.append(
                {
                    "rgb": source_rgb_t,
                    "target_rgb": target_rgb[:, t].detach().cpu(),
                    "flow": flow_rs,
                    "jacobian": J,
                    "curr_track": curr,
                    "trgt_track": trgt,
                    "target_view_widths": target_view_widths,
                }
            )
        return torch.stack(actions, dim=1), vis_frames

    @staticmethod
    def _xy_to_linear_index(xy: Tensor, height: int, width: int) -> Tensor:
        xy_round = torch.round(xy).long()
        x = xy_round[..., 0].clamp(0, width - 1)
        y = xy_round[..., 1].clamp(0, height - 1)
        return y * width + x

    @staticmethod
    def _summarize_displacements(
        disp: Tensor,
        valid: Tensor | None = None,
    ) -> dict[str, float]:
        disp_flat = disp.detach().reshape(-1, disp.shape[-1]).float()
        total_count = int(disp_flat.shape[0])
        if valid is not None:
            valid_mask = valid.detach().reshape(-1) > 0.5
            valid_count = int(valid_mask.sum().item())
            disp_sel = disp_flat[valid_mask] if valid_count > 0 else None
        else:
            valid_count = total_count
            disp_sel = disp_flat

        if disp_sel is None or disp_sel.numel() == 0:
            return {
                "count_total": float(total_count),
                "count_selected": float(valid_count),
                "disp_x_min": float("nan"),
                "disp_x_max": float("nan"),
                "disp_y_min": float("nan"),
                "disp_y_max": float("nan"),
                "disp_norm_min": float("nan"),
                "disp_norm_max": float("nan"),
                "disp_norm_mean": float("nan"),
                "disp_norm_p95": float("nan"),
            }

        disp_x = disp_sel[:, 0]
        disp_y = disp_sel[:, 1]
        disp_norm = disp_sel.norm(dim=-1)
        return {
            "count_total": float(total_count),
            "count_selected": float(valid_count),
            "disp_x_min": float(disp_x.min().item()),
            "disp_x_max": float(disp_x.max().item()),
            "disp_y_min": float(disp_y.min().item()),
            "disp_y_max": float(disp_y.max().item()),
            "disp_norm_min": float(disp_norm.min().item()),
            "disp_norm_max": float(disp_norm.max().item()),
            "disp_norm_mean": float(disp_norm.mean().item()),
            "disp_norm_p95": float(torch.quantile(disp_norm, 0.95).item()),
        }

    def _track_outlier_mask(
        self,
        disp: Tensor,
        target_view_widths: list[int],
    ) -> Tensor:
        max_view_width = (
            float(max(target_view_widths))
            if target_view_widths
            else float(disp.shape[-2] if disp.ndim >= 2 else 1)
        )
        dx_limit = (
            float(self.cfg.max_track_abs_dx)
            if self.cfg.max_track_abs_dx is not None
            else max(max_view_width - 1.0, 1.0)
        )
        norm_limit = (
            float(self.cfg.max_track_disp_norm)
            if self.cfg.max_track_disp_norm is not None
            else max(max_view_width - 1.0, 1.0)
        )
        disp_norm = disp.norm(dim=-1)
        return ((disp[..., 0].abs() >= dx_limit) | (disp_norm >= norm_limit)).float()

    def _resize_track_frame(
        self,
        tracks: Dict[str, Any],
        timestep: int,
        target_size: Tuple[int, int],
        source_view_widths: list[int] | None = None,
        target_view_widths: list[int] | None = None,
    ) -> Dict[str, Tensor]:
        height, width = target_size
        source_h, source_w = tracks.get("image_size", (height, width))
        scale_y = float(height) / float(source_h)

        xy_src = tracks["xy_src"][:, timestep].to(self.device).float()
        disp = tracks["disp"][:, timestep].to(self.device).float()
        valid = tracks["valid"][:, timestep].to(self.device).float()
        finite_tracks = (
            torch.isfinite(xy_src).all(dim=-1)
            & torch.isfinite(disp).all(dim=-1)
            & torch.isfinite(valid)
        )
        xy_src = torch.nan_to_num(
            xy_src, nan=0.0, posinf=1.0e6, neginf=-1.0e6
        ).clamp(-1.0e6, 1.0e6)
        disp = torch.nan_to_num(
            disp, nan=0.0, posinf=1.0e6, neginf=-1.0e6
        ).clamp(-1.0e6, 1.0e6)
        valid = torch.nan_to_num(valid, nan=0.0, posinf=0.0, neginf=0.0)
        valid = valid * finite_tracks.float()
        xy_tgt = xy_src + disp

        if (
            source_view_widths is not None
            and target_view_widths is not None
            and len(source_view_widths) > 1
        ):
            xy_src_resized = xy_src.clone()
            xy_src_resized[..., 0] = self._map_x_between_view_layouts(
                xy_src[..., 0],
                source_view_widths,
                target_view_widths,
            )
            xy_src_resized[..., 1] *= scale_y

            xy_tgt_resized = xy_tgt.clone()
            xy_tgt_resized[..., 0] = self._map_x_between_view_layouts(
                xy_tgt[..., 0],
                source_view_widths,
                target_view_widths,
            )
            xy_tgt_resized[..., 1] *= scale_y
            disp_resized = xy_tgt_resized - xy_src_resized
        else:
            scale_x = float(width) / float(source_w)
            xy_src_resized = xy_src.clone()
            xy_src_resized[..., 0] *= scale_x
            xy_src_resized[..., 1] *= scale_y

            disp_resized = disp.clone()
            disp_resized[..., 0] *= scale_x
            disp_resized[..., 1] *= scale_y
            xy_tgt_resized = xy_src_resized + disp_resized

        in_bounds_src = (
            (xy_src_resized[..., 0] >= 0)
            & (xy_src_resized[..., 0] <= (width - 1))
            & (xy_src_resized[..., 1] >= 0)
            & (xy_src_resized[..., 1] <= (height - 1))
        )
        in_bounds_tgt = (
            (xy_tgt_resized[..., 0] >= 0)
            & (xy_tgt_resized[..., 0] <= (width - 1))
            & (xy_tgt_resized[..., 1] >= 0)
            & (xy_tgt_resized[..., 1] <= (height - 1))
        )
        valid = valid * (in_bounds_src & in_bounds_tgt).float()

        xy_min = torch.tensor([0.0, 0.0], device=self.device)
        xy_max = torch.tensor([width - 1.0, height - 1.0], device=self.device)
        xy_src_resized = xy_src_resized.clamp(min=xy_min, max=xy_max)
        xy_tgt_resized = xy_tgt_resized.clamp(min=xy_min, max=xy_max)

        return {
            "xy_src": xy_src_resized,
            "xy_tgt": xy_tgt_resized,
            "disp": disp_resized,
            "valid": valid,
            "idx_src": self._xy_to_linear_index(xy_src_resized, height, width),
        }

    def _track_rgb_chunk_to_actions(
        self,
        obs: PolicyObservation,
        source_rgb: Tensor,
        tracks: Dict[str, Any],
        source_view_widths: list[int],
        target_rgb: Tensor | None = None,
        lam_override: float | None = None,
    ) -> Tuple[Tensor, list[Dict[str, Any]]]:
        """Compute actions from RGB plus sparse AllTracker displacements."""
        B, _, C, _, _ = source_rgb.shape
        track_steps = int(tracks["disp"].shape[1])
        if self.dynamics_model is None:
            return torch.zeros(B, track_steps, C, device=source_rgb.device), []

        num_steps = min(source_rgb.shape[1], track_steps)
        actions = []
        vis_frames: list[Dict[str, Any]] = []
        for t in range(num_steps):
            rgb_t, jacobian_flat, jacobian_pixel, target_size, target_view_widths = (
                self._compute_jacobian_from_rgb_tensor(
                    source_rgb[:, t].to(self.device),
                    source_view_widths,
                    view_keys=obs.view_keys,
                )
            )

            track_frame = self._resize_track_frame(
                tracks,
                t,
                target_size,
                source_view_widths=source_view_widths,
                target_view_widths=target_view_widths,
            )
            idx_src = (
                track_frame["idx_src"]
                .long()
                .clamp(0, target_size[0] * target_size[1] - 1)
            )
            gather_idx = (
                idx_src.unsqueeze(-1)
                .unsqueeze(-1)
                .expand(-1, -1, 2, jacobian_pixel.shape[-1])
            )
            jacobian_sparse = torch.gather(jacobian_pixel, dim=1, index=gather_idx)
            jacobian_sparse = rearrange(jacobian_sparse, "b n s c -> b (n s) c")

            raw_disp = track_frame["disp"]
            disp = raw_disp * self.cfg.motion_plan_scale
            motion_plan = rearrange(disp, "b n s -> b (n s)")
            control_track_mask = self._control_track_mask(
                obs,
                track_frame["xy_src"][..., 0],
                target_view_widths,
            )
            # Reject implausible tracker outputs before applying any user-tuned
            # motion scaling so scaling does not change the outlier heuristic.
            outlier_mask = self._track_outlier_mask(raw_disp, target_view_widths)
            weights = track_frame["valid"] * control_track_mask * (1.0 - outlier_mask)
            track_stats = self._summarize_displacements(raw_disp, track_frame["valid"])
            control_track_stats = self._summarize_displacements(disp, weights)
            outlier_stats = {
                "count_total": float(outlier_mask.numel()),
                "count_dropped": float((outlier_mask > 0.5).sum().item()),
            }
            if self.cfg.controller.weight_flow_thresh > 0:
                weights = (
                    weights
                    * (
                        disp.norm(dim=-1) > self.cfg.controller.weight_flow_thresh
                    ).float()
                )
            weights = weights.repeat_interleave(2, dim=1)

            J_s, y_s, weights_s = self._preprocess_solve_inputs(
                jacobian_sparse, motion_plan, weights,
                path_kind="track",
                target_view_widths=target_view_widths,
                track_xs=track_frame["xy_src"][..., 0],
            )
            du, _ = self.controller.solve(
                J_s,
                y_s,
                weights_s,
                lam_override=lam_override,
            )
            actions.append(du)
            vis_frames.append(
                {
                    "rgb": rgb_t,
                    "target_rgb": (
                        target_rgb[:, t].detach().cpu()
                        if target_rgb is not None
                        else None
                    ),
                    "jacobian": jacobian_flat,
                    "curr_track": track_frame["xy_src"],
                    "trgt_track": (track_frame["xy_src"] + disp).clamp(
                        min=torch.tensor([0.0, 0.0], device=self.device),
                        max=torch.tensor(
                            [target_size[1] - 1.0, target_size[0] - 1.0],
                            device=self.device,
                        ),
                    ),
                    "curr_visible": track_frame["valid"] > 0.5,
                    "control_visible": weights.reshape(weights.shape[0], -1, 2)[..., 0]
                    > 0.5,
                    "target_view_widths": target_view_widths,
                    "track_stats": track_stats,
                    "control_track_stats": control_track_stats,
                    "outlier_stats": outlier_stats,
                }
            )
        return torch.stack(actions, dim=1), vis_frames
