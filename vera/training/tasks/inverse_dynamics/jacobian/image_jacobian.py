import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, cast

import numpy as np
import torch
import torch.distributed as dist
import wandb
from einops import rearrange
from lightning.pytorch.utilities.types import STEP_OUTPUT
from vera.training.base import BasePytorchAlgo, BasePytorchAlgoCfg
from vera.models.inverse_dynamics.jacobian.base import (
    InputCommand,
    InputObservation,
    JacobianFieldInterface,
    JacobianFieldOutput,
)
from omegaconf import DictConfig, OmegaConf

from vera.models.inverse_dynamics.jacobian.registry import (
    resolve_model_cfg,
    resolve_model_instance,
)
from vera.datasets.normalization import (
    denormalize_flow_tensor,
    denormalize_jacobian_tensor,
)
from vera.training.diagnostics.jacobian import JacobianDiagnosticsMixin
from vera.training.tensor_formatting import (
    flatten_time_dim,
    flatten_time_view_dim,
    flow_to_image_with_denom,
)
from vera.training.losses.jacobian import JacobianLossesMixin
from vera.utils import jacobian_utils
from vera.utils.logging_utils import get_sanity_metrics, safe_asdict
from torch import Tensor
from torch.optim.optimizer import Optimizer


@dataclass
class CheckpointCfg:
    reset_optimizer: bool = False
    strict: bool = True


@dataclass
class LRSchedulerCfg:
    name: Literal["constant_with_warmup"]
    num_warmup_steps: int = 1000


@dataclass
class OptimizerCfg:
    name: Literal["adamw", "adam", "sgd"] = "adamw"

    lr: float = 1e-4
    weight_decay: float = 1e-3

    beta: Tuple[float, float] = (0.9, 0.99)
    lr_scheduler: LRSchedulerCfg = field(
        default_factory=lambda: LRSchedulerCfg(name="constant_with_warmup")
    )


@dataclass
class LoggingCfg:
    loss_freq: int = 100
    grad_norm_freq: Optional[int] = None
    deterministic: Optional[int] = None
    max_num_videos: int = 4
    max_validation_batches: int = 1
    max_validation_samples: int = 1
    max_validation_frames: Optional[int] = 4
    max_validation_views: Optional[int] = 1
    max_grad_stride_mismatch_names: int = 8


@dataclass
class ImageJacobianCfg(BasePytorchAlgoCfg):
    name: Literal["image_jacobian"]
    robot_name: str = ""

    compile: bool = False

    model: Any = field(default=None)
    optimizer: OptimizerCfg = field(default_factory=OptimizerCfg)
    logging: LoggingCfg = field(default_factory=LoggingCfg)
    checkpoint: CheckpointCfg = field(default_factory=CheckpointCfg)
    image_size: List[int] = field(default_factory=lambda: [252, 252])
    supervision: Literal["flow", "tracks", "flow+tracks"] = "tracks"
    flow_loss: Literal["mse", "charbonnier"] = "charbonnier"
    flow_charbonnier_eps: float = 1e-3
    motion_aware_flow_weighting: bool = False
    motion_aware_flow_threshold: float = 0.02
    motion_aware_moving_weight: float = 4.0
    view_flow_balance_mode: Literal["none", "active_pixels"] = "none"
    view_balance_min_active_ratio: float = 0.01
    view_balance_max_view_weight: float = 5.0
    view_balanced_flow_loss: bool = False
    log_flow_per_view: bool = False
    inverse_action_weight: float = 1e-3
    inverse_action_damping: float = 1e-2
    # pmap-style regularization (adapted from VGGT point-map loss). All OFF by default.
    flow_gradient_weight: float = 0.0
    jacobian_tv_weight: float = 0.0
    jacobian_tv_edge_aware: bool = True
    jacobian_tv_edge_beta: float = 10.0
    predict_uncertainty: bool = False
    pmap_uncertainty_weight: float = 0.0
    # Upper cap applied to the predicted confidence inside the aleatoric loss
    # (0 = disabled). Bounds the `conf * residual` gradient multiplier on the flow
    # head when the flow residual stays high.
    pmap_confidence_clamp: float = 0.0


class ImageJacobian(JacobianDiagnosticsMixin, JacobianLossesMixin, BasePytorchAlgo):
    """
    An algorithm for training image jacobian models
    """

    cfg: ImageJacobianCfg
    model: JacobianFieldInterface

    def __init__(self, cfg: ImageJacobianCfg):
        super().__init__(cfg)
        self._train_start_time_s: float | None = None
        self._param_partition_logged = False
        self._current_batch_ready_time_s: float | None = None
        self._current_batch_idx: int | None = None
        self._current_batch_should_log = False
        self._last_batch_end_time_s: float | None = None
        self._last_batch_wait_s: float | None = None
        self._last_training_step_s: float | None = None
        self._last_training_logging_s: float | None = None
        self._last_batch_total_s: float | None = None
        self._before_backward_start_s: float | None = None
        self._last_backward_s: float | None = None
        self._last_optimizer_step_s: float | None = None
        self._last_post_training_step_s: float | None = None
        self._last_unattributed_step_s: float | None = None
        self._last_compute_timing: Dict[str, float] = {}
        self._last_grad_logging_s: float | None = None
        self._last_grad_stride_metrics: Dict[str, float] = {}
        self._reported_grad_stride_mismatch = False
        self._validation_start_time_s: float | None = None
        self._validation_forward_s = 0.0
        self._validation_visualization_s = 0.0
        self._validation_media_log_s = 0.0
        self._validation_batches_seen = 0
        self._validation_video_groups_logged = 0

    def _validation_namespace(self, dataloader_idx: int = 0) -> str:
        datamodule = getattr(getattr(self, "trainer", None), "datamodule", None)
        names = getattr(datamodule, "validation_dataloader_names", None)
        if names and 0 <= int(dataloader_idx) < len(names):
            return f"validation/{names[int(dataloader_idx)]}"
        return "validation"

    # ---------------------------------------------------------------------
    # Prepare Model, Optimizer, and Metrics
    # ---------------------------------------------------------------------

    def _build_model(self):
        # Allow TF32-backed matmuls on Ampere+ GPUs; this is a safe speed win for training.
        torch.set_float32_matmul_precision("high")
        # Backward compat: old checkpoints had image_size at algorithm level only.
        model_cfg_input = self.cfg.model
        if not hasattr(model_cfg_input, "__dataclass_fields__"):
            if isinstance(model_cfg_input, DictConfig):
                cfg_dict = OmegaConf.to_container(model_cfg_input, resolve=True)
            else:
                cfg_dict = dict(model_cfg_input)
            if "image_size" not in cfg_dict and getattr(self.cfg, "image_size", None) is not None:
                algo_sz = self.cfg.image_size
                cfg_dict["image_size"] = (
                    int(algo_sz[0]) if isinstance(algo_sz, (list, tuple)) else int(algo_sz)
                )
            model_cfg_input = cfg_dict
        model_cfg = resolve_model_cfg(model_cfg_input)
        model = resolve_model_instance(model_cfg)
        self.model = cast(
            JacobianFieldInterface,
            torch.compile(model, disable=not self.cfg.compile),
        )

    def configure_optimizers(self):
        if hasattr(self.model, "get_optimizer_param_groups"):
            transition_params = getattr(self.model, "get_optimizer_param_groups")(
                base_lr=self.cfg.lr
            )
        else:
            transition_params = list(self.model.parameters())

        optimizer_dynamics = torch.optim.AdamW(
            transition_params,
            lr=self.cfg.lr,
            weight_decay=self.cfg.optimizer.weight_decay,
            betas=self.cfg.optimizer.beta,
        )

        return {
            "optimizer": optimizer_dynamics,
        }

    # ---------------------------------------------------------------------
    # Training
    # ---------------------------------------------------------------------

    def on_train_start(self) -> None:
        self._train_start_time_s = time.perf_counter()
        self._param_partition_logged = False


    def on_train_batch_start(self, batch: Any, batch_idx: int) -> None:
        now = time.perf_counter()
        self._current_batch_ready_time_s = now
        self._current_batch_idx = int(batch_idx)
        self._current_batch_should_log = batch_idx % self.cfg.logging.loss_freq == 0
        self._last_backward_s = None
        self._last_optimizer_step_s = None
        self._last_post_training_step_s = None
        self._last_unattributed_step_s = None
        self._last_grad_stride_metrics = {}
        if self._last_batch_end_time_s is not None:
            self._last_batch_wait_s = now - self._last_batch_end_time_s

    def on_train_batch_end(
        self,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        end_t = time.perf_counter()
        if self._current_batch_ready_time_s is not None:
            self._last_batch_total_s = end_t - self._current_batch_ready_time_s
        if self._last_batch_total_s is not None and self._last_training_step_s is not None:
            post_training_step_s = self._last_batch_total_s - self._last_training_step_s
            self._last_post_training_step_s = post_training_step_s
            unattributed = post_training_step_s
            for value in (
                self._last_training_logging_s,
                self._last_backward_s,
                self._last_optimizer_step_s,
                self._last_grad_logging_s,
            ):
                if value is not None:
                    unattributed -= value
            self._last_unattributed_step_s = unattributed
        self._last_batch_end_time_s = end_t
        if self._current_batch_should_log:
            self._log_timing_metrics("training")
        super().on_train_batch_end(outputs, batch, batch_idx)


    def _model_supports_joint_multiview(self) -> bool:
        return bool(getattr(self.model, "supports_joint_multiview", False))

    @staticmethod
    def _prepare_model_inputs(
        *,
        rgb: Tensor,
        du: Tensor,
        flow_gt: Optional[Tensor],
        joint_multiview: bool,
    ) -> tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor], Tensor, Optional[Tensor]]:
        flow_gt_btv: Optional[Tensor] = None

        if rgb.ndim == 6:
            bsz, tlen, num_views, _, _, _ = rgb.shape
            if joint_multiview:
                model_rgb = rearrange(rgb, "b t v c h w -> (b t) v c h w")
                model_du = flatten_time_dim(du)
                loss_du = du[:, :, None, :].expand(-1, -1, num_views, -1)
                loss_du = flatten_time_view_dim(loss_du)
                view_ids = torch.arange(num_views, device=rgb.device, dtype=torch.long)
                view_ids = view_ids.view(1, 1, num_views).expand(bsz, tlen, num_views)
                view_ids = rearrange(view_ids, "b t v -> (b t) v")
                if flow_gt is not None:
                    flow_gt_btv = flow_gt
                    flow_gt = flatten_time_view_dim(flow_gt)
                return model_rgb, model_du, flow_gt, flow_gt_btv, loss_du, view_ids

            model_du = du[:, :, None, :].expand(-1, -1, num_views, -1)
            model_du = flatten_time_view_dim(model_du)
            view_ids = torch.arange(num_views, device=rgb.device, dtype=torch.long)
            view_ids = view_ids.view(1, 1, num_views).expand(bsz, tlen, num_views)
            view_ids = flatten_time_view_dim(view_ids)
            model_rgb = flatten_time_view_dim(rgb)
            if flow_gt is not None:
                flow_gt_btv = flow_gt
                flow_gt = flatten_time_view_dim(flow_gt)
            return model_rgb, model_du, flow_gt, flow_gt_btv, model_du, view_ids

        model_du, model_rgb, flow_gt = [
            flatten_time_dim(x) if x is not None else None for x in (du, rgb, flow_gt)
        ]
        if model_rgb is None or model_du is None:
            raise ValueError("rgb and du must be present when preparing model inputs.")
        view_ids = torch.zeros(model_rgb.shape[0], device=model_rgb.device, dtype=torch.long)
        return model_rgb, model_du, flow_gt, None, model_du, view_ids

    @staticmethod
    def _flatten_joint_model_output(model_output: JacobianFieldOutput) -> JacobianFieldOutput:
        jacobian = model_output.jacobian
        optical_flow = model_output.optical_flow
        scene_flow = model_output.scene_flow

        if jacobian.ndim == 6:
            jacobian = rearrange(jacobian, "b v c s h w -> (b v) c s h w")
        if optical_flow.ndim == 5:
            optical_flow = rearrange(optical_flow, "b v s h w -> (b v) s h w")
        if scene_flow is not None and scene_flow.ndim == 5:
            scene_flow = rearrange(scene_flow, "b v s h w -> (b v) s h w")

        flow_confidence = model_output.flow_confidence
        if flow_confidence is not None and flow_confidence.ndim == 5:
            flow_confidence = rearrange(flow_confidence, "b v s h w -> (b v) s h w")

        return JacobianFieldOutput(
            jacobian=jacobian,
            optical_flow=optical_flow,
            scene_flow=scene_flow,
            flow_confidence=flow_confidence,
        )

    @staticmethod
    def _select_joint_view_output(
        model_output: JacobianFieldOutput,
        view_idx: int,
    ) -> JacobianFieldOutput:
        if model_output.jacobian.ndim != 6 or model_output.optical_flow.ndim != 5:
            raise ValueError("Expected joint multi-view model output.")
        scene_flow = None
        if model_output.scene_flow is not None:
            if model_output.scene_flow.ndim != 5:
                raise ValueError("Expected scene_flow to match joint multi-view layout.")
            scene_flow = model_output.scene_flow[:, view_idx]
        flow_confidence = None
        if model_output.flow_confidence is not None:
            flow_confidence = model_output.flow_confidence[:, view_idx]
        return JacobianFieldOutput(
            jacobian=model_output.jacobian[:, view_idx],
            optical_flow=model_output.optical_flow[:, view_idx],
            scene_flow=scene_flow,
            flow_confidence=flow_confidence,
        )

    def training_step(self, batch, batch_idx, namespace="training") -> STEP_OUTPUT:
        should_log = batch_idx % self.cfg.logging.loss_freq == 0
        step_t0 = time.perf_counter()
        (
            losses,
            loss_metrics,
            total_loss,
            model_output,
            diagnostics,
            compute_timing,
        ) = self._compute_loss(batch, namespace=namespace, collect_diagnostics=should_log)
        self._last_training_step_s = time.perf_counter() - step_t0
        self._last_compute_timing = compute_timing

        if should_log:
            log_t0 = time.perf_counter()
            self._log_losses(losses, loss_metrics, total_loss, diagnostics, namespace)
            self._log_training_speed()

            # sanity checks
            self._log_sanity_metric_dict("sanity/input/", get_sanity_metrics(batch))
            self._log_sanity_metric_dict(
                "sanity/output/", get_sanity_metrics(safe_asdict(model_output))
            )
            self._last_training_logging_s = time.perf_counter() - log_t0
        else:
            self._last_training_logging_s = None

        return {
            "loss": total_loss,
            "losses": losses,
        }

    def on_before_backward(self, loss: Tensor) -> None:
        self._before_backward_start_s = time.perf_counter()

    def on_after_backward(self) -> None:
        if self._before_backward_start_s is not None:
            self._last_backward_s = time.perf_counter() - self._before_backward_start_s
        else:
            self._last_backward_s = None
        self._last_grad_stride_metrics = self._collect_grad_stride_metrics()

    def on_before_optimizer_step(self, optimizer: Optimizer) -> None:
        if (
            self.cfg.logging.grad_norm_freq
            and self.global_step % self.cfg.logging.grad_norm_freq == 0
        ):
            t0 = time.perf_counter()
            self._log_parameter_partition_summary()
            self._log_gradient_groups()
            self._last_grad_logging_s = time.perf_counter() - t0
        else:
            self._last_grad_logging_s = None

    def optimizer_step(self, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        out = super().optimizer_step(*args, **kwargs)
        self._last_optimizer_step_s = time.perf_counter() - t0
        return out

    # ---------------------------------------------------------------------
    # Validation & Test
    # ---------------------------------------------------------------------

    @torch.no_grad()
    def on_validation_start(self) -> None:
        self._validation_start_time_s = time.perf_counter()
        self._validation_forward_s = 0.0
        self._validation_visualization_s = 0.0
        self._validation_media_log_s = 0.0
        self._validation_batches_seen = 0
        self._validation_video_groups_logged = 0

    @torch.no_grad()
    def validation_step(
        self,
        batch,
        batch_idx,
        dataloader_idx: int = 0,
        namespace: str | None = None,
    ) -> STEP_OUTPUT:
        if namespace is None:
            namespace = self._validation_namespace(dataloader_idx)
            
        if batch_idx >= int(self.cfg.logging.max_validation_batches):
            # All ranks return together at the same batch_idx — consistent.
            return

        (
            losses,
            loss_metrics,
            total_loss,
            _,
            diagnostics,
            _,
        ) = self._compute_loss(
            batch,
            namespace=namespace,
            collect_diagnostics=True,
        )
        self._log_losses(
            losses,
            loss_metrics,
            total_loss,
            diagnostics,
            namespace=namespace,
        )

        # Past this point, only rank 0 emits viz/media (no sync_dist calls).
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        if not self.trainer.is_global_zero:
            return

        step_t0 = time.perf_counter()
        step_forward_s = 0.0
        step_visualization_s = 0.0
        step_media_log_s = 0.0
        du = batch["du"]  # B x T x nq
        rgb = batch["rgb"]  # B x T x 3 x H x W or B x T x V x 3 x H x W
        gt_flow = batch.get("flow")  # B x T x 2 x H x W or B x T x V x 2 x H x W
        tracks = batch.get("tracks")  # dict or None
        self._validation_batches_seen += 1

        if rgb.ndim == 6:
            B, T, V, _, H, W = rgb.shape
        else:
            B, T, _, H, W = rgb.shape
            V = 1

        meta = self.dataset_metadata or {}
        view_names = meta.get("views") or meta.get("camera_views")

        K = min(B, int(self.cfg.logging.max_validation_samples))
        max_frames = self.cfg.logging.max_validation_frames
        vis_frames = T if max_frames is None else min(T, int(max_frames))
        max_views = self.cfg.logging.max_validation_views
        view_count = V if max_views is None else min(V, int(max_views))
        max_video_groups = max(0, int(self.cfg.logging.max_num_videos))
        video_groups_logged = int(self._validation_video_groups_logged)
        joint_multiview = bool(V > 1 and self._model_supports_joint_multiview())

        for b in range(K):
            joint_output_bt: JacobianFieldOutput | None = None
            gt_flow_joint_bt = gt_flow[b] if (gt_flow is not None and joint_multiview) else None
            if joint_multiview:
                view_ids_bt = torch.arange(V, device=rgb.device, dtype=torch.long)
                view_ids_bt = view_ids_bt.view(1, V).expand(T, V)
                model_t0 = time.perf_counter()
                joint_output_bt = self.model(
                    InputObservation(rgb=rgb[b], view_ids=view_ids_bt),
                    InputCommand(du=du[b]),
                )
                model_elapsed = time.perf_counter() - model_t0
                self._validation_forward_s += model_elapsed
                step_forward_s += model_elapsed
            for v in range(view_count):
                if self._validation_video_groups_logged >= max_video_groups:
                    return
                view_name = (
                    view_names[v]
                    if isinstance(view_names, list) and v < len(view_names)
                    else f"view{v}"
                )
                vis_dict = {
                    "video/grid": [],
                }

                # Scaling: dataset feeds flow_scaled = oflow_scale * flow_physical; model predicts flow_scaled.
                # For visualization we convert to physical: flow_physical = flow_scaled / oflow_scale.
                # Jacobian: J_model = d(flow_scaled)/d(du_norm); after action_scale we have d(flow_scaled)/d(du_phys);
                # for physical pixel motion per du we divide by oflow_scale.
                robot_name = (
                    (self.dataset_metadata or {}).get("robot_name")
                    or self.cfg.robot_name
                    or "pusher"
                )

                # Fixed set of track indices from first frame for temporal continuity
                track_keep_indices: Optional[Tensor] = None
                if tracks is not None:
                    xy_src_0, _, _, _ = self._get_tracks_at_frame(tracks, b, v, 0, V)
                    H_vis, W_vis = rgb.shape[-2], rgb.shape[-1]
                    track_keep_indices = self._compute_track_keep_indices(
                        xy_src_0, H_vis, W_vis, sparsity=300
                    )

                if joint_multiview:
                    rgb_bt = rgb[b, :, v]
                    gt_flow_bt = gt_flow_joint_bt[:, v] if gt_flow_joint_bt is not None else None
                    if joint_output_bt is None:
                        raise RuntimeError("Joint VGGT validation output was not computed.")
                    out_bt = self._select_joint_view_output(joint_output_bt, v)
                else:
                    rgb_bt = rgb[b, :, v] if rgb.ndim == 6 else rgb[b]  # (T, 3, H, W)
                    gt_flow_bt = None
                    if gt_flow is not None:
                        gt_flow_bt = (
                            gt_flow[b, :, v] if gt_flow.ndim == 6 else gt_flow[b]
                        )
                    view_ids_bt = torch.full(
                        (rgb_bt.shape[0],),
                        fill_value=int(v if V > 1 else 0),
                        device=rgb_bt.device,
                        dtype=torch.long,
                    )
                    model_t0 = time.perf_counter()
                    out_bt = self.model(
                        InputObservation(rgb=rgb_bt, view_ids=view_ids_bt),
                        InputCommand(du=du[b]),
                    )
                    model_elapsed = time.perf_counter() - model_t0
                    self._validation_forward_s += model_elapsed
                    step_forward_s += model_elapsed

                # Precompute an episode-shared magnitude denominator for the
                # HSV flow viz so that low-motion frames render dark instead
                # of having sub-pixel noise amplified by a per-frame max.
                # We use the max-norm across pred AND gt (both denormalized
                # to physical pixel units) so the two viz panels are directly
                # visually comparable at the same color scale.
                pred_full_phys = denormalize_flow_tensor(
                    out_bt.optical_flow.float(), self.dataset_metadata
                )  # (T, 2, H, W)
                ep_denom = float(
                    torch.sqrt((pred_full_phys ** 2).sum(dim=1)).max().item()
                )
                if gt_flow_bt is not None:
                    gt_full_phys = denormalize_flow_tensor(
                        gt_flow_bt.float(), self.dataset_metadata
                    )
                    ep_denom = max(
                        ep_denom,
                        float(torch.sqrt((gt_full_phys ** 2).sum(dim=1)).max().item()),
                    )
                else:
                    gt_full_phys = None
                # Avoid divide-by-zero on dead-still episodes.
                ep_denom = max(ep_denom, 1e-3)

                vis_t0 = time.perf_counter()
                for t in range(vis_frames):
                    rgb_btv = rgb_bt[t]  # (3, H, W)
                    gt_flow_btv = gt_flow_bt[t] if gt_flow_bt is not None else None

                    # ----------------------------
                    # Dense flow (convert to physical pixel flow for viz)
                    # ----------------------------
                    pred_flow_phys = pred_full_phys[t]
                    vis_pred_flow = flow_to_image_with_denom(
                        pred_flow_phys, denom=ep_denom
                    ).cpu().numpy()
                    if gt_flow_btv is not None:
                        gt_flow_phys = gt_full_phys[t]
                        vis_gt_flow = flow_to_image_with_denom(
                            gt_flow_phys, denom=ep_denom
                        ).cpu().numpy()
                    else:
                        vis_gt_flow = np.zeros_like(vis_pred_flow)

                    # ----------------------------
                    # Jacobian (d(flow_physical)/d(du_phys) for arrow viz)
                    # Use a near-square sub-tile grid + resize so high-dim
                    # Jacobians (e.g. 16-DOF allegro hand) fit a single
                    # H×W slot in the composite layout below.
                    # ----------------------------
                    denorm_jacobian_phys = denormalize_jacobian_tensor(
                        out_bt.jacobian[t : t + 1],
                        self.dataset_metadata,
                        cmd_dim=out_bt.jacobian.shape[-4],
                    )
                    num_cmd_jac = denorm_jacobian_phys.shape[-4]
                    jac_grid_shape = self._near_square_grid(num_cmd_jac)
                    vis_jacobian = jacobian_utils.visualize_jacobian(
                        denorm_jacobian_phys,
                        robot_name=robot_name,
                        flow_scale=0.1,
                        grid_shape=jac_grid_shape,
                        target_hw=(H, W),
                    )

                    # ----------------------------
                    # Track visualization (fixed track set from t=0 for continuity)
                    # ----------------------------
                    if tracks is not None:
                        xy_src, pixel_selector, gt_disp, visibility = (
                            self._get_tracks_at_frame(tracks, b, v, t, V)
                        )
                        flow_pred = rearrange(
                            out_bt.optical_flow[t : t + 1], "b c h w -> b h w c"
                        )  # (1,H,W,2)
                        flow_flat = flow_pred.view(1, -1, 2)  # (1,HW,2)
                        flow_hw = flow_flat.shape[1]  # H*W
                        # Clamp indices so gather never goes out of bounds (avoids CUDA assert
                        # when track data was produced at different resolution or has bad indices).
                        pixel_selector_safe = pixel_selector.clamp(0, flow_hw - 1)
                        valid_mask = (
                            (pixel_selector >= 0) & (pixel_selector < flow_hw)
                        ).to(device=visibility.device, dtype=visibility.dtype)
                        visibility_safe = visibility * valid_mask
                        pred_disp = torch.gather(
                            flow_flat,
                            dim=1,
                            index=pixel_selector_safe[None, :, None]
                            .long()
                            .expand(1, -1, 2),
                        )[
                            0
                        ]  # (N,2)
                        track_vis = self.visualize_pixel_motion(
                            xy_src=xy_src,
                            pixel_selector=pixel_selector_safe,
                            gt_pixel_motion=gt_disp,
                            pred_pixel_motion=pred_disp,
                            gt_pixel_visibility=visibility_safe,
                            rgb=rgb_btv,
                            sparsity=300,
                            keep_indices=track_keep_indices,
                        )
                    else:
                        track_vis = np.zeros((3, H, W), dtype=np.uint8)

                    # ----------------------------
                    # 2x3 composite grid:
                    #   row 1: [RGB | Jacobian | Tracks]
                    #   row 2: [GT flow | Pred flow | |pred-gt|]
                    # All tiles share H×W; jacobian is pre-resized to (H, W)
                    # so the layout stays balanced for any cmd_dim.
                    # ----------------------------
                    rgb_np = (rgb_btv.cpu().numpy() * 255).astype(np.uint8)
                    flow_err = np.abs(
                        vis_pred_flow.astype(np.int16) - vis_gt_flow.astype(np.int16)
                    ).clip(0, 255).astype(np.uint8)

                    top_row = np.concatenate(
                        [
                            self._add_panel_label(rgb_np, "RGB"),
                            self._add_panel_label(vis_jacobian, f"Jacobian ({num_cmd_jac}d)"),
                            self._add_panel_label(track_vis, "Tracks (red:gt blue:pred)"),
                        ],
                        axis=2,
                    )
                    bottom_row = np.concatenate(
                        [
                            self._add_panel_label(vis_gt_flow, "Flow gt"),
                            self._add_panel_label(vis_pred_flow, "Flow pred"),
                            self._add_panel_label(flow_err, "Flow |pred-gt|"),
                        ],
                        axis=2,
                    )
                    vis_grid = np.concatenate([top_row, bottom_row], axis=1)
                    vis_dict["video/grid"].append(vis_grid)
                vis_elapsed = time.perf_counter() - vis_t0
                self._validation_visualization_s += vis_elapsed
                step_visualization_s += vis_elapsed

                # ----------------------------
                # Log one video per batch element / view
                # ----------------------------
                media_t0 = time.perf_counter()
                log_dict = {
                    f"{namespace}/{k}/b{b}/{view_name}": wandb.Video(
                        np.stack(vframes, axis=0),
                        fps=12,
                        format="mp4",
                        caption=(
                            "row1: RGB | Jacobian | Tracks  "
                            "row2: GT flow | Pred flow | |pred-gt|  "
                            "(tracks: red=gt, blue=pred)"
                        ),
                    )
                    for k, vframes in vis_dict.items()
                }

                self.logger.experiment.log(
                    {**log_dict, "trainer/global_step": self.global_step}
                )
                media_elapsed = time.perf_counter() - media_t0
                self._validation_media_log_s += media_elapsed
                step_media_log_s += media_elapsed
                video_groups_logged += 1
                self._validation_video_groups_logged += 1

        step_elapsed = time.perf_counter() - step_t0
        residual = (
            step_elapsed - step_forward_s - step_visualization_s - step_media_log_s
        )
        if residual > 0:
            self._validation_visualization_s += residual

    @torch.no_grad()
    def on_validation_end(self) -> None:
        if not getattr(self.trainer, "is_global_zero", False):
            return
        if self._validation_start_time_s is None or self.logger is None:
            return

        total_s = time.perf_counter() - self._validation_start_time_s
        self.logger.experiment.log(
            {
                "perf/validation/wall_s": total_s,
                "perf/validation/model_forward_s": self._validation_forward_s,
                "perf/validation/visualization_s": self._validation_visualization_s,
                "perf/validation/media_log_s": self._validation_media_log_s,
                "perf/validation/batches_seen": float(self._validation_batches_seen),
                "perf/validation/video_groups_logged": float(
                    self._validation_video_groups_logged
                ),
                "trainer/global_step": self.global_step,
            }
        )


    def on_validation_epoch_start(self) -> None:
        if self.cfg.logging.deterministic is not None:
            self.generator = torch.Generator(device=self.device).manual_seed(
                self.global_rank
                + self.trainer.world_size * self.cfg.logging.deterministic
            )

    def on_validation_epoch_end(self) -> None:
        self.generator = None

    def test_step(self, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        return self.validation_step(*args, **kwargs, namespace="test")

    def on_test_epoch_start(self) -> None:
        self.on_validation_epoch_start()

    def on_test_epoch_end(self) -> None:
        self.on_validation_epoch_end()

    # ---------------------------------------------------------------------
    # Checkpoint Utils
    # ---------------------------------------------------------------------
    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        # If using torch.compile, un-wrap keys before saving
        if self.cfg.compile:
            checkpoint["state_dict"] = {
                k.replace("_orig_mod.", ""): v
                for k, v in checkpoint["state_dict"].items()
            }

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        print("Loading checkpoint...")

        if self.cfg.compile:
            checkpoint["state_dict"] = {
                (
                    k.replace("model.", "model._orig_mod.", 1)
                    if k.startswith("model.") and "_orig_mod." not in k
                    else k
                ): v
                for k, v in checkpoint["state_dict"].items()
            }
            print("Adjusted checkpoint keys for torch.compile.")

        super().on_load_checkpoint(checkpoint)

        if self.cfg.checkpoint.reset_optimizer:
            checkpoint["optimizer_states"] = []

    def _adapt_state_dict_for_compile(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        assert isinstance(state_dict, dict), type(state_dict)

        if not self.cfg.compile:
            return state_dict

        adapted = {}
        for k, v in state_dict.items():
            if k.startswith("model.") and "_orig_mod." not in k:
                k = k.replace("model.", "model._orig_mod.", 1)
            adapted[k] = v

        print("Adapted state_dict keys for torch.compile. type:", type(adapted))

        return adapted
