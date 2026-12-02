"""Metric logging, diagnostics and motion visualization for the Jacobian IDM task."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from einops import rearrange
from jaxtyping import Float, Int
from torch import Tensor

from vera.datasets.normalization import denormalize_flow_tensor
from vera.models.inverse_dynamics.jacobian.base import JacobianFieldOutput


class JacobianDiagnosticsMixin:
    @staticmethod
    def _sanitize_metric_key(name: str) -> str:
        return name.replace(".", "/")

    def _log_scalar_group(
        self,
        prefix: str,
        metrics: Dict[str, float | int | Tensor],
        *,
        on_step: bool,
        on_epoch: bool,
    ) -> None:
        for key, value in metrics.items():
            if isinstance(value, Tensor):
                if value.numel() != 1:
                    continue
                value = value.detach()
                if not torch.isfinite(value):
                    continue
            elif isinstance(value, float) and not math.isfinite(value):
                continue
            self.log(
                f"{prefix}{self._sanitize_metric_key(key)}",
                value,
                on_step=on_step,
                on_epoch=on_epoch,
                sync_dist=True,
            )

    def _log_sanity_metric_dict(self, prefix: str, metrics: Dict[str, float | int]) -> None:
        self._log_scalar_group(
            prefix,
            metrics,
            on_step=True,
            on_epoch=False,
        )

    def _log_training_speed(self) -> None:
        if self._train_start_time_s is None:
            self._train_start_time_s = time.perf_counter()

        elapsed_hours = max((time.perf_counter() - self._train_start_time_s) / 3600.0, 1e-9)
        world_size = max(int(getattr(self.trainer, "world_size", 1)), 1)
        gpu_hours = elapsed_hours * float(world_size)
        completed_steps = float(self.global_step + 1)

        perf_metrics = {
            "wall_hours": elapsed_hours,
            "gpu_hours": gpu_hours,
            "steps_per_wall_hour": completed_steps / elapsed_hours,
            "steps_per_gpu_hour": completed_steps / gpu_hours,
        }
        self._log_scalar_group(
            "perf/training/",
            perf_metrics,
            on_step=True,
            on_epoch=False,
        )

    def _log_timing_metrics(self, namespace: str) -> None:
        timing_metrics: Dict[str, float] = {}
        if self._last_batch_wait_s is not None:
            timing_metrics["batch_wait_s"] = self._last_batch_wait_s
        if self._last_training_step_s is not None:
            timing_metrics["training_step_s"] = self._last_training_step_s
        if self._last_training_logging_s is not None:
            timing_metrics["training_logging_s"] = self._last_training_logging_s
        if self._last_batch_total_s is not None:
            timing_metrics["batch_total_s"] = self._last_batch_total_s
        if self._last_backward_s is not None:
            timing_metrics["backward_s"] = self._last_backward_s
        if self._last_optimizer_step_s is not None:
            timing_metrics["optimizer_step_s"] = self._last_optimizer_step_s
        if self._last_post_training_step_s is not None:
            timing_metrics["post_training_step_s"] = self._last_post_training_step_s
        if self._last_unattributed_step_s is not None:
            timing_metrics["unattributed_step_s"] = self._last_unattributed_step_s
        if self._last_grad_logging_s is not None:
            timing_metrics["grad_logging_s"] = self._last_grad_logging_s
        timing_metrics.update(self._last_compute_timing)
        timing_metrics.update(self._last_grad_stride_metrics)
        for key, value in timing_metrics.items():
            self.log(
                f"perf/{namespace}/{self._sanitize_metric_key(key)}",
                value,
                on_step=True,
                on_epoch=False,
                sync_dist=False,
            )

    def _log_parameter_partition_summary(self) -> None:
        if self._param_partition_logged:
            return

        active_tensors = 0
        frozen_tensors = 0
        active_elements = 0
        frozen_elements = 0
        for _, param in self.model.named_parameters():
            n = int(param.numel())
            if param.requires_grad:
                active_tensors += 1
                active_elements += n
            else:
                frozen_tensors += 1
                frozen_elements += n

        self._log_scalar_group(
            "params/",
            {
                "active_tensors": active_tensors,
                "frozen_tensors": frozen_tensors,
                "active_elements": active_elements,
                "frozen_elements": frozen_elements,
            },
            on_step=True,
            on_epoch=False,
        )
        self._param_partition_logged = True

    def _log_gradient_groups(self) -> None:
        grad_metrics: Dict[str, float] = {}
        total_sq = 0.0
        active_with_grad = 0
        active_missing_grad = 0
        frozen_with_grad = 0

        for name, param in self.model.named_parameters():
            prefix = "active" if param.requires_grad else "frozen"
            if param.grad is None:
                if param.requires_grad:
                    active_missing_grad += 1
                continue
            grad = param.grad.detach()
            if not torch.isfinite(grad).all():
                continue
            norm_val = float(torch.linalg.vector_norm(grad).item())
            grad_metrics[f"{prefix}/{name}"] = norm_val
            total_sq += norm_val * norm_val
            if param.requires_grad:
                active_with_grad += 1
            else:
                frozen_with_grad += 1

        grad_metrics["summary/active_with_grad_tensors"] = float(active_with_grad)
        grad_metrics["summary/active_missing_grad_tensors"] = float(active_missing_grad)
        grad_metrics["summary/frozen_with_grad_tensors"] = float(frozen_with_grad)
        grad_metrics["summary/total"] = math.sqrt(total_sq)

        self._log_scalar_group(
            "grad_norm/",
            grad_metrics,
            on_step=True,
            on_epoch=False,
        )

    def _collect_grad_stride_metrics(self) -> Dict[str, float]:
        mismatched_tensors = 0
        mismatched_elements = 0
        channels_last_grad_tensors = 0
        mismatched_names: list[str] = []

        for name, param in self.model.named_parameters():
            grad = param.grad
            if grad is None:
                continue
            if tuple(grad.stride()) == tuple(param.stride()):
                continue

            mismatched_tensors += 1
            mismatched_elements += int(param.numel())
            if grad.ndim == 4 and grad.is_contiguous(memory_format=torch.channels_last):
                channels_last_grad_tensors += 1
            if len(mismatched_names) < int(self.cfg.logging.max_grad_stride_mismatch_names):
                mismatched_names.append(
                    f"{name}: param_stride={tuple(param.stride())}, grad_stride={tuple(grad.stride())}"
                )

        if mismatched_names and not self._reported_grad_stride_mismatch:
            print(
                "[ImageJacobian] Grad stride mismatches detected:\n  "
                + "\n  ".join(mismatched_names)
            )
            self._reported_grad_stride_mismatch = True

        return {
            "grad_stride_mismatch_tensors": float(mismatched_tensors),
            "grad_stride_mismatch_elements": float(mismatched_elements),
            "grad_stride_mismatch_channels_last_tensors": float(
                channels_last_grad_tensors
            ),
        }

    def _collect_diagnostics(
        self,
        model_output: JacobianFieldOutput,
        du: Float[Tensor, "b c_dim"],
        flow_gt: Optional[Float[Tensor, "b s_dim h w"]],
        tracks: Optional[Dict[str, Tensor]],
    ) -> Dict[str, Tensor]:
        jacobian = model_output.jacobian.detach().to(torch.float32)
        pred_flow = model_output.optical_flow.detach().to(torch.float32)
        du_detached = du.detach().to(torch.float32)
        diagnostics: Dict[str, Tensor] = {
            "jacobian_std": jacobian.std(),
            "pred_flow_std": pred_flow.std(),
            "du_norm_mean": du_detached.norm(dim=-1).mean(),
            "jacobian_abs_mean": jacobian.abs().mean(),
        }

        du_mean = du_detached.mean(dim=0)
        du_std = du_detached.std(dim=0, unbiased=False)
        zero_action_model = self._get_zero_action_model_tensor(
            device=du_detached.device,
            dtype=du_detached.dtype,
            cmd_dim=du_detached.shape[-1],
        )
        for dim_idx in range(du_detached.shape[-1]):
            diagnostics[f"du_dim{dim_idx}_mean"] = du_mean[dim_idx]
            diagnostics[f"du_dim{dim_idx}_std"] = du_std[dim_idx]
            diagnostics[f"zero_action_model_dim{dim_idx}"] = zero_action_model[dim_idx]

        jacobian_cmd_rms = torch.sqrt(jacobian.pow(2).mean(dim=(0, 2, 3, 4)))
        for dim_idx in range(jacobian.shape[1]):
            diagnostics[f"jacobian_cmd{dim_idx}_rms"] = jacobian_cmd_rms[dim_idx]

        jacobian_pixel_rms = torch.sqrt(jacobian.pow(2).mean(dim=(1, 2)))
        diagnostics["jacobian_near_zero_frac_1e-4"] = (
            jacobian_pixel_rms < 1e-4
        ).float().mean()
        zero_flow_model = self._get_zero_flow_model_tensor(
            device=pred_flow.device,
            dtype=pred_flow.dtype,
            spatial_dim=pred_flow.shape[1],
        )
        pred_flow_mean = pred_flow.mean(dim=(0, 2, 3))
        pred_flow_std = pred_flow.std(dim=(0, 2, 3), unbiased=False)
        for channel_idx in range(pred_flow.shape[1]):
            diagnostics[f"pred_flow_ch{channel_idx}_mean"] = pred_flow_mean[channel_idx]
            diagnostics[f"pred_flow_ch{channel_idx}_std"] = pred_flow_std[channel_idx]
            diagnostics[f"zero_flow_model_ch{channel_idx}"] = zero_flow_model[channel_idx]

        if flow_gt is not None:
            flow_gt = flow_gt.detach().to(torch.float32)
            gt_flow_std = flow_gt.std()
            diagnostics["gt_flow_std"] = gt_flow_std
            diagnostics["gt_flow_norm_mean"] = flow_gt.norm(dim=1).mean()
            diagnostics["pred_gt_flow_std_ratio"] = (
                pred_flow.std() / gt_flow_std.clamp_min(1e-6)
            )
            gt_flow_mean = flow_gt.mean(dim=(0, 2, 3))
            gt_flow_std_per_channel = flow_gt.std(dim=(0, 2, 3), unbiased=False)
            for channel_idx in range(flow_gt.shape[1]):
                diagnostics[f"gt_flow_ch{channel_idx}_mean"] = gt_flow_mean[channel_idx]
                diagnostics[f"gt_flow_ch{channel_idx}_std"] = (
                    gt_flow_std_per_channel[channel_idx]
                )

        if tracks is not None:
            pred_disp, gt_disp, valid_mask = self._gather_track_motion(model_output, tracks)
            if valid_mask.any():
                gt_disp_valid = gt_disp[valid_mask]
                pred_disp_valid = pred_disp[valid_mask]
                diagnostics["gt_track_motion_std"] = gt_disp_valid.detach().std()
                diagnostics["pred_track_motion_std"] = pred_disp_valid.detach().std()
                diagnostics["gt_track_motion_norm_mean"] = (
                    gt_disp_valid.detach().norm(dim=-1).mean()
                )
                diagnostics["pred_track_motion_norm_mean"] = (
                    pred_disp_valid.detach().norm(dim=-1).mean()
                )

        return diagnostics

    @staticmethod
    def _add_panel_label(image_chw: np.ndarray, label: str) -> np.ndarray:
        # Add a 22-px black header strip ABOVE the panel and write the label
        # there. The previous implementation overwrote the top 24 px of the
        # panel itself, which hid the top sub-cells of high-DOF Jacobian grids
        # and the top portion of track-motion panels.
        c, h, w = image_chw.shape
        label_h = 22
        header = np.zeros((label_h, w, 3), dtype=np.uint8)  # HWC, black
        cv2.putText(
            header,
            label,
            (8, label_h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        header_chw = header.transpose(2, 0, 1)
        return np.concatenate([header_chw, image_chw], axis=1)

    @staticmethod
    def _concat_side_by_side(left_chw: np.ndarray, right_chw: np.ndarray) -> np.ndarray:
        if left_chw.shape[1:] != right_chw.shape[1:]:
            raise ValueError(
                f"Expected matching spatial size, got {left_chw.shape} and {right_chw.shape}"
            )
        return np.concatenate([left_chw, right_chw], axis=2)

    @staticmethod
    def _stack_grid(top_chw: np.ndarray, bottom_chw: np.ndarray) -> np.ndarray:
        if top_chw.shape[2] != bottom_chw.shape[2]:
            raise ValueError(
                f"Expected matching widths, got {top_chw.shape} and {bottom_chw.shape}"
            )
        return np.concatenate([top_chw, bottom_chw], axis=1)

    @staticmethod
    def _near_square_grid(n: int) -> Tuple[int, int]:
        # Pick (grid_h, grid_w) close to square so per-channel jacobian tiles
        # don't degenerate into a 2×N strip for high-DOF robots (16-DOF allegro
        # → 4×4, 23-DOF drake → 5×5 with padding).
        if n <= 0:
            raise ValueError(f"_near_square_grid expected n>0, got {n}")
        grid_h = max(int(round(n ** 0.5)), 1)
        grid_w = (n + grid_h - 1) // grid_h
        return grid_h, grid_w

    @staticmethod
    def _get_tracks_at_frame(
        tracks: Any,
        b: int,
        v: int,
        t: int,
        V: int,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Return (xy_src, pixel_selector, gt_disp, visibility) for batch b, view v, time t.
        Handles list[dict] vs dict and variable ndim of track tensors.
        """
        if isinstance(tracks, list):
            tr = tracks[b]
            idx_src = tr["idx_src"]
            if idx_src.ndim == 3:  # (T,V,N)
                xy_src = tr["xy_src"][t, v]
                pixel_selector = tr["idx_src"][t, v]
                gt_disp = tr["disp"][t, v]
                visibility = tr["valid"][t, v]
            elif idx_src.ndim == 2:  # (T,N)
                xy_src = tr["xy_src"][t]
                pixel_selector = tr["idx_src"][t]
                gt_disp = tr["disp"][t]
                visibility = tr["valid"][t]
            else:
                raise ValueError(f"Unexpected tracks idx_src shape: {idx_src.shape}")
        else:
            tr = tracks
            idx_src = tr["idx_src"]
            if idx_src.ndim == 4:  # (B,T,V,N)
                xy_src = tr["xy_src"][b, t, v]
                pixel_selector = tr["idx_src"][b, t, v]
                gt_disp = tr["disp"][b, t, v]
                visibility = tr["valid"][b, t, v]
            elif idx_src.ndim == 3:  # (B,T,N)
                xy_src = tr["xy_src"][b, t]
                pixel_selector = tr["idx_src"][b, t]
                gt_disp = tr["disp"][b, t]
                visibility = tr["valid"][b, t]
            elif idx_src.ndim == 2:  # (T,N)
                xy_src = tr["xy_src"][t]
                pixel_selector = tr["idx_src"][t]
                gt_disp = tr["disp"][t]
                visibility = tr["valid"][t]
            else:
                raise ValueError(f"Unexpected tracks idx_src shape: {idx_src.shape}")
        return xy_src, pixel_selector, gt_disp, visibility

    @staticmethod
    def _compute_track_keep_indices(
        xy_src: Float[Tensor, "num_points 2"],
        H: int,
        W: int,
        sparsity: int = 100,
    ) -> Int[Tensor, "num_keep"]:
        """
        Choose a fixed subset of track indices using spatial grid (one per cell).
        Use the same logic as visualize_pixel_motion sparsification so that
        when we pass these indices to all frames, the same tracks are shown
        over time for visual continuity.
        """
        N = xy_src.shape[0]
        base_area = 8 * 8
        approx_arrows = max(int((H * W) / base_area / max(sparsity / 100.0, 1e-3)), 1)
        approx_arrows = min(approx_arrows, N)
        grid_size = max(int(np.sqrt(approx_arrows)), 1)
        gx = max(W // grid_size, 1)
        gy = max(H // grid_size, 1)
        x = xy_src[:, 0]
        y = xy_src[:, 1]
        cell_x = torch.div(x, gx, rounding_mode="floor").long()
        cell_y = torch.div(y, gy, rounding_mode="floor").long()
        cell_x = cell_x.clamp(0, W // gx)
        cell_y = cell_y.clamp(0, H // gy)
        num_x = (W // gx) + 1
        cell_id = cell_y * num_x + cell_x  # (N,)
        max_cell = cell_id.max().item() + 1
        first_idx = torch.full((max_cell,), N, device=cell_id.device, dtype=torch.long)
        idx = torch.arange(N, device=cell_id.device)
        first_idx.scatter_reduce_(0, cell_id, idx, reduce="amin", include_self=True)
        unique_indices = first_idx[first_idx < N]
        keep = torch.zeros(N, dtype=torch.bool, device=cell_id.device)
        keep[unique_indices] = True
        return torch.where(keep)[0]

    def visualize_pixel_motion(
        self,
        xy_src: Float[Tensor, "num_points 2"],  # tracked positions (x,y)
        pixel_selector: Int[Tensor, "num_points"],  # for gathering pred flow
        gt_pixel_motion: Float[Tensor, "num_points 2"],
        pred_pixel_motion: Float[Tensor, "num_points 2"],
        gt_pixel_visibility: Float[Tensor, "num_points"],
        rgb: Float[Tensor, "3 H W"],
        sparsity: int = 100,  # higher -> fewer arrows
        motion_thresh: float = 0.05,  # de-normalized pixels; very small by default
        keep_indices: Optional[Int[Tensor, "num_keep"]] = None,
    ):
        """
        Lagrangian track visualization.
        Red  = GT motion
        Blue = predicted motion

        If keep_indices is provided, only those track indices are drawn (e.g. from
        first frame for temporal consistency). Otherwise sparsification is done
        per-call via spatial grid.
        """
        # --------------------------------------------------
        # Scale (no in-place ops): undo oflow normalization
        # Datasets set oflow_scale in metadata (from config or derived from oflow_std).
        # --------------------------------------------------
        gt_motion = denormalize_flow_tensor(gt_pixel_motion, self.dataset_metadata)
        pred_motion = denormalize_flow_tensor(
            pred_pixel_motion,
            self.dataset_metadata,
        )

        H, W = rgb.shape[1], rgb.shape[2]

        if keep_indices is not None:
            # Use a fixed set of tracks (e.g. from first frame) for visual continuity
            N_cur = xy_src.shape[0]
            valid = keep_indices < N_cur
            keep_indices = keep_indices[valid]
            xy_src = xy_src[keep_indices]
            gt_motion = gt_motion[keep_indices]
            pred_motion = pred_motion[keep_indices]
            visibility = gt_pixel_visibility[keep_indices]
        else:
            # Per-call sparsification (spatial grid)
            base_area = 8 * 8
            approx_arrows = max(
                int((H * W) / base_area / max(sparsity / 100.0, 1e-3)), 1
            )
            approx_arrows = min(approx_arrows, int(xy_src.shape[0]))
            grid_size = max(int(np.sqrt(approx_arrows)), 1)
            gx = max(W // grid_size, 1)
            gy = max(H // grid_size, 1)
            x = xy_src[:, 0]
            y = xy_src[:, 1]
            cell_x = torch.div(x, gx, rounding_mode="floor").long()
            cell_y = torch.div(y, gy, rounding_mode="floor").long()
            cell_x = cell_x.clamp(0, W // gx)
            cell_y = cell_y.clamp(0, H // gy)
            num_x = (W // gx) + 1
            cell_id = cell_y * num_x + cell_x  # (N,)
            N = cell_id.shape[0]
            max_cell = cell_id.max().item() + 1
            first_idx = torch.full(
                (max_cell,), N, device=cell_id.device, dtype=torch.long
            )
            idx = torch.arange(N, device=cell_id.device)
            first_idx.scatter_reduce_(0, cell_id, idx, reduce="amin", include_self=True)
            unique_indices = first_idx[first_idx < N]
            keep = torch.zeros(N, dtype=torch.bool, device=cell_id.device)
            keep[unique_indices] = True
            xy_src = xy_src[keep]
            gt_motion = gt_motion[keep]
            pred_motion = pred_motion[keep]
            visibility = gt_pixel_visibility[keep]

        # --------------------------------------------------
        # Image prep (with supersampling for low-res)
        # --------------------------------------------------
        rgb_np = np.ascontiguousarray(
            (rgb.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        )

        short_side = float(min(H, W))
        scale_canvas = 3 if short_side <= 256 else 1
        if scale_canvas > 1:
            canvas = cv2.resize(
                rgb_np,
                (W * scale_canvas, H * scale_canvas),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            canvas = rgb_np

        # --------------------------------------------------
        # Arrow geometry (lengths scale with image size)
        # --------------------------------------------------
        # viz_scale = 0.50 * short_side
        viz_scale = 1.0

        def to_canvas(pt):
            return (int(pt[0] * scale_canvas), int(pt[1] * scale_canvas))

        # --------------------------------------------------
        # Draw arrows
        # --------------------------------------------------
        for i in range(xy_src.shape[0]):
            if visibility[i] <= 0.5:
                continue

            x0, y0 = xy_src[i]
            gt_dx, gt_dy = gt_motion[i]
            pr_dx, pr_dy = pred_motion[i]

            # skip only truly tiny motion (use vector norm in de-normalized pixels)
            gt_norm = torch.sqrt(gt_dx**2 + gt_dy**2)
            pr_norm = torch.sqrt(pr_dx**2 + pr_dy**2)
            if gt_norm <= motion_thresh and pr_norm <= motion_thresh:
                continue

            # Arrows are scaled proportionally with image size (no min/max clipping)
            start = to_canvas((x0, y0))
            gt_end = to_canvas((x0 + viz_scale * gt_dx, y0 + viz_scale * gt_dy))
            pr_end = to_canvas((x0 + viz_scale * pr_dx, y0 + viz_scale * pr_dy))

            # Colors: GT = red, Pred = blue (RGB format)
            gt_color = (255, 0, 0)  # Red in RGB
            pr_color = (0, 0, 255)  # Blue in RGB
            outline_color = (0, 0, 0)

            def draw_arrow(end_pt, color):
                cv2.arrowedLine(canvas, start, end_pt, outline_color, 4, tipLength=0.35)
                cv2.arrowedLine(canvas, start, end_pt, color, 2, tipLength=0.25)

            draw_arrow(gt_end, gt_color)
            draw_arrow(pr_end, pr_color)

        # Downsample back to original resolution if we supersampled
        if scale_canvas > 1:
            canvas = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)

        return rearrange(canvas, "h w c -> c h w")

    def _log_losses(
        self,
        losses: dict[str, Tensor],
        loss_metrics: dict[str, Tensor],
        total_loss: Tensor,
        diagnostics: dict[str, Tensor],
        namespace: str,
    ):
        log_kwargs = dict(
            on_step=(namespace == "training"),
            on_epoch=(namespace != "training"),
            sync_dist=True,
            add_dataloader_idx=False,
        )

        self.log(f"loss/{namespace}/total", total_loss, **log_kwargs)

        for name, value in losses.items():
            self.log(
                f"loss/{namespace}/{self._sanitize_metric_key(name)}",
                value,
                **log_kwargs,
            )
        for name, value in loss_metrics.items():
            self.log(
                f"loss/{namespace}/{self._sanitize_metric_key(name)}",
                value,
                **log_kwargs,
            )

        inverse_action_mse = diagnostics.get("du_hat_flow_mse")
        if inverse_action_mse is None:
            inverse_action_mse = diagnostics.get("du_hat_tracks_mse")
        if inverse_action_mse is not None:
            self.log(
                f"metrics/{namespace}/action_mse",
                inverse_action_mse,
                **log_kwargs,
            )

        for name, value in diagnostics.items():
            self.log(
                f"diagnostics/{namespace}/{self._sanitize_metric_key(name)}",
                value,
                **log_kwargs,
            )
