"""Flow, track and inverse-action losses of the Jacobian IDM task."""
from __future__ import annotations

import time
from contextlib import nullcontext
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from vera.datasets.normalization import (
    get_action_normalization_metadata,
    get_flow_normalization_metadata,
    get_jacobian_action_scale_tensor,
)
from vera.models.inverse_dynamics.jacobian.base import (
    InputCommand,
    InputObservation,
    JacobianFieldOutput,
)
from vera.training.tensor_formatting import flatten_time_dim, flatten_time_view_dim


class JacobianLossesMixin:
    def _get_action_scale_tensor(self, device: torch.device, cmd_dim: int) -> Tensor:
        return get_jacobian_action_scale_tensor(
            self.dataset_metadata,
            device=device,
            dtype=torch.float32,
            cmd_dim=cmd_dim,
        )

    def _get_zero_action_model_tensor(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        cmd_dim: int,
    ) -> Tensor:
        action_meta = get_action_normalization_metadata(self.dataset_metadata)
        zero = torch.zeros(cmd_dim, device=device, dtype=dtype)
        mode = str(action_meta.get("action_normalization_mode", "none"))
        if mode in {"none", "symmetric_percentile"}:
            return zero
        if (
            mode == "minmax"
            and action_meta.get("action_min") is not None
            and action_meta.get("action_max") is not None
        ):
            amin = torch.as_tensor(
                action_meta["action_min"], device=device, dtype=dtype
            )
            amax = torch.as_tensor(
                action_meta["action_max"], device=device, dtype=dtype
            )
            return ((zero - amin) / (amax - amin + 1e-8)) * 2.0 - 1.0
        return zero

    def _get_zero_flow_model_tensor(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        spatial_dim: int,
    ) -> Tensor:
        flow_meta = get_flow_normalization_metadata(self.dataset_metadata)
        zero = torch.zeros(spatial_dim, device=device, dtype=dtype)
        mode = str(flow_meta.get("flow_normalization_mode", "scale"))
        if mode in {"scale", "symmetric_percentile"}:
            return zero
        if (
            mode == "percentile_minmax"
            and flow_meta.get("oflow_percentile_min") is not None
            and flow_meta.get("oflow_percentile_max") is not None
        ):
            fmin = torch.as_tensor(
                flow_meta["oflow_percentile_min"], device=device, dtype=dtype
            )
            fmax = torch.as_tensor(
                flow_meta["oflow_percentile_max"], device=device, dtype=dtype
            )
            return ((zero - fmin) / (fmax - fmin + 1e-8)) * 2.0 - 1.0
        return zero

    @staticmethod
    def _flatten_tracks(tracks: Dict[str, Tensor]) -> Dict[str, Tensor]:
        xy = tracks["xy_src"]
        disp = tracks["disp"]
        valid = tracks["valid"]
        idx = tracks["idx_src"]

        if idx.ndim == 4:  # (B,T,V,N)
            xy, disp, valid, idx = map(flatten_time_view_dim, (xy, disp, valid, idx))
        elif idx.ndim == 3:  # (B,T,N)
            xy, disp, valid, idx = map(flatten_time_dim, (xy, disp, valid, idx))
        elif idx.ndim == 2:  # (T,N) or already flattened
            pass
        else:
            raise ValueError(f"Unexpected tracks idx_src shape: {idx.shape}")

        return {
            "xy_src": xy,
            "disp": disp,
            "valid": valid,
            "idx_src": idx,
        }

    def _gather_track_motion(
        self,
        model_output: JacobianFieldOutput,
        tracks: Dict[str, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        tracks_flat = self._flatten_tracks(tracks)
        idx = tracks_flat["idx_src"]
        disp = tracks_flat["disp"]
        valid = tracks_flat["valid"] > 0

        flow_pred = rearrange(
            model_output.optical_flow,
            "b c h w -> b h w c",
        )
        if idx.shape[0] != flow_pred.shape[0]:
            raise ValueError(
                "Tracks batch size does not match model output: "
                f"tracks={idx.shape[0]} vs pred={flow_pred.shape[0]}"
            )

        flow_flat = flow_pred.view(flow_pred.shape[0], -1, flow_pred.shape[-1])
        flow_hw = flow_flat.shape[1]
        idx_safe = idx.clamp(0, flow_hw - 1).long()
        idx_valid = (idx >= 0) & (idx < flow_hw)
        valid_mask = valid & idx_valid
        pred_disp = torch.gather(
            flow_flat,
            dim=1,
            index=idx_safe[..., None].expand(-1, -1, flow_flat.shape[-1]),
        )

        return pred_disp, disp, valid_mask

    def _solve_action_least_squares(
        self,
        jacobian_matrix: Float[Tensor, "b num_rows c_dim"],
        motion: Float[Tensor, "b num_rows"],
        row_weights: Optional[Float[Tensor, "b num_rows"]] = None,
    ) -> Float[Tensor, "b c_dim"]:
        autocast_ctx = (
            torch.amp.autocast("cuda", enabled=False)
            if jacobian_matrix.is_cuda
            else nullcontext()
        )
        with autocast_ctx:
            cmd_dim = jacobian_matrix.shape[-1]
            J = jacobian_matrix.to(dtype=torch.float32)
            y = motion.to(dtype=torch.float32)

            if row_weights is None:
                weights = torch.ones_like(y, dtype=torch.float32)
            else:
                weights = row_weights.to(dtype=torch.float32).clamp_min(0.0)

            sqrt_weights = torch.sqrt(weights)
            J_weighted = J * sqrt_weights.unsqueeze(-1)
            y_weighted = y * sqrt_weights

            jtj = torch.bmm(J_weighted.transpose(1, 2), J_weighted).to(torch.float32)
            jty = torch.bmm(
                J_weighted.transpose(1, 2), y_weighted.unsqueeze(-1)
            ).to(torch.float32)
            eye = torch.eye(cmd_dim, device=jtj.device, dtype=torch.float32).unsqueeze(0)
            diag_mean = jtj.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True)
            ridge = (
                float(self.cfg.inverse_action_damping) * diag_mean.clamp_min(1.0)
            ).unsqueeze(-1)
            jtj = jtj + ridge * eye
            du_hat = torch.linalg.solve(jtj, jty).squeeze(-1)

        return du_hat

    def _recover_action_from_dense_flow(
        self,
        jacobian: Float[Tensor, "b c_dim s_dim h w"],
        flow_gt: Float[Tensor, "b s_dim h w"],
    ) -> Float[Tensor, "b c_dim"]:
        jacobian_matrix = rearrange(jacobian, "b c s h w -> b (s h w) c")
        motion = rearrange(flow_gt, "b s h w -> b (s h w)")
        return self._solve_action_least_squares(jacobian_matrix, motion)

    def _recover_action_from_tracks(
        self,
        jacobian: Float[Tensor, "b c_dim s_dim h w"],
        tracks: Dict[str, Tensor],
    ) -> Float[Tensor, "b c_dim"]:
        tracks_flat = self._flatten_tracks(tracks)
        idx = tracks_flat["idx_src"]
        disp = tracks_flat["disp"]
        valid = tracks_flat["valid"] > 0

        jacobian_flat = rearrange(jacobian, "b c s h w -> b (h w) s c")
        num_rows = jacobian_flat.shape[1]
        idx_safe = idx.clamp(0, num_rows - 1).long()
        idx_valid = (idx >= 0) & (idx < num_rows)
        valid_mask = valid & idx_valid
        jacobian_sparse = torch.gather(
            jacobian_flat,
            dim=1,
            index=idx_safe[..., None, None].expand(
                -1, -1, jacobian_flat.shape[-2], jacobian_flat.shape[-1]
            ),
        )

        jacobian_matrix = rearrange(jacobian_sparse, "b n s c -> b (n s) c")
        motion = rearrange(disp, "b n s -> b (n s)")
        row_weights = rearrange(
            valid_mask[..., None].expand(-1, -1, disp.shape[-1]),
            "b n s -> b (n s)",
        ).to(dtype=jacobian.dtype)
        return self._solve_action_least_squares(jacobian_matrix, motion, row_weights)

    def _compute_inverse_action_loss(
        self,
        model_output: JacobianFieldOutput,
        du: Float[Tensor, "b c_dim"],
        flow_gt: Optional[Float[Tensor, "b s_dim h w"]],
        tracks: Optional[Dict[str, Tensor]],
    ) -> tuple[Optional[Tensor], Dict[str, Tensor]]:
        diagnostics: Dict[str, Tensor] = {}

        du_hat = None
        source = None
        if flow_gt is not None:
            du_hat = self._recover_action_from_dense_flow(model_output.jacobian, flow_gt)
            source = "flow"
        elif tracks is not None:
            du_hat = self._recover_action_from_tracks(model_output.jacobian, tracks)
            source = "tracks"

        if du_hat is None or source is None:
            return None, diagnostics

        du_hat_safe = torch.nan_to_num(
            du_hat.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_(-10.0, 10.0)
        du_target = du.to(torch.float32)
        residual = du_hat_safe - du_target
        diagnostics[f"du_hat_{source}_std"] = du_hat_safe.detach().std()
        diagnostics[f"du_hat_{source}_norm_mean"] = (
            du_hat_safe.detach().norm(dim=-1).mean()
        )
        diagnostics[f"du_hat_{source}_mse"] = residual.detach().pow(2).mean()
        diagnostics[f"du_hat_{source}_smooth_l1"] = F.smooth_l1_loss(
            du_hat_safe,
            du_target,
            beta=1.0,
        ).detach()
        diagnostics[f"du_hat_{source}_finite_ratio"] = torch.isfinite(du_hat).float().mean()

        if self.cfg.inverse_action_weight <= 0:
            return None, diagnostics

        loss = float(self.cfg.inverse_action_weight) * F.smooth_l1_loss(
            du_hat_safe,
            du_target,
            beta=1.0,
        )
        return loss, diagnostics

    def _track_loss(
        self,
        model_output: JacobianFieldOutput,
        tracks: Dict[str, Tensor],
    ) -> Tensor:
        """
        Sparse supervision using motion tracks.
        """

        pred_disp, gt_disp, valid_mask = self._gather_track_motion(model_output, tracks)
        if not valid_mask.any():
            return model_output.optical_flow.sum() * 0.0

        return self._dense_flow_loss(
            pred_disp[valid_mask],
            gt_disp[valid_mask],
        )

    def _dense_flow_loss(
        self,
        pred_flow: Tensor,
        flow_gt: Tensor,
    ) -> Tensor:
        if pred_flow.shape != flow_gt.shape:
            raise RuntimeError(
                "Flow shape mismatch before loss computation: "
                f"pred_flow.shape={tuple(pred_flow.shape)}, "
                f"flow_gt.shape={tuple(flow_gt.shape)}. "
                "This usually means the dataset flow geometry does not match the "
                "model output geometry (for example, stale metadata cache paths "
                "still pointing to raw full-resolution flow instead of the derived "
                "train-resolution cache)."
            )
        if self.cfg.flow_loss == "mse":
            return F.mse_loss(pred_flow, flow_gt)

        if self.cfg.flow_loss == "charbonnier":
            diff = pred_flow - flow_gt
            eps = self.cfg.flow_charbonnier_eps
            return torch.sqrt(diff.pow(2) + eps**2).mean()

        raise ValueError(f"Unsupported flow loss: {self.cfg.flow_loss}")

    def _flow_pixel_loss_btv(self, pred_flow_btv: Tensor, flow_gt_btv: Tensor) -> Tensor:
        if pred_flow_btv.shape != flow_gt_btv.shape:
            raise RuntimeError(
                "Flow shape mismatch before pixelwise loss computation: "
                f"pred_flow_btv.shape={tuple(pred_flow_btv.shape)}, "
                f"flow_gt_btv.shape={tuple(flow_gt_btv.shape)}"
            )
        if self.cfg.flow_loss == "mse":
            return (pred_flow_btv - flow_gt_btv).pow(2).mean(dim=3)
        if self.cfg.flow_loss == "charbonnier":
            eps = self.cfg.flow_charbonnier_eps
            return torch.sqrt((pred_flow_btv - flow_gt_btv).pow(2) + eps**2).mean(dim=3)
        raise ValueError(f"Unsupported flow loss: {self.cfg.flow_loss}")

    def _get_view_names(self, num_views: int) -> list[str]:
        meta = self.dataset_metadata or {}
        raw_names = meta.get("views") or meta.get("camera_views")
        names: list[str] = []
        for view_idx in range(num_views):
            if isinstance(raw_names, list) and view_idx < len(raw_names):
                names.append(str(raw_names[view_idx]))
            else:
                names.append(f"view{view_idx}")
        return names

    def _active_pixel_balanced_flow_loss_per_view(
        self,
        *,
        pred_flow_btv: Tensor,
        flow_gt_btv: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        pixel_loss = self._flow_pixel_loss_btv(pred_flow_btv, flow_gt_btv)
        gt_mag = torch.linalg.vector_norm(flow_gt_btv, dim=3)
        moving_mask = gt_mag > float(self.cfg.motion_aware_flow_threshold)
        moving = moving_mask.to(pixel_loss.dtype)

        active_counts = moving.sum(dim=(0, 1, 3, 4))
        total_per_view = float(moving.shape[0] * moving.shape[1] * moving.shape[3] * moving.shape[4])
        active_ratio = active_counts / max(total_per_view, 1.0)

        active_loss = (pixel_loss * moving).sum(dim=(0, 1, 3, 4)) / active_counts.clamp_min(1.0)
        fallback_loss = pixel_loss.mean(dim=(0, 1, 3, 4))
        view_losses = torch.where(active_counts > 0, active_loss, fallback_loss)

        min_ratio = max(float(self.cfg.view_balance_min_active_ratio), 1e-6)
        max_weight = max(float(self.cfg.view_balance_max_view_weight), 1.0)
        view_weights = (1.0 / active_ratio.clamp_min(min_ratio)).clamp_max(max_weight)
        view_weights = view_weights / view_weights.mean().clamp_min(1e-6)
        return view_losses, active_ratio, view_weights

    def _dense_flow_loss_per_view(
        self,
        *,
        pred_flow_btv: Tensor,
        flow_gt_btv: Tensor,
    ) -> Tensor:
        if pred_flow_btv.shape != flow_gt_btv.shape:
            raise RuntimeError(
                "Flow shape mismatch before per-view loss computation: "
                f"pred_flow_btv.shape={tuple(pred_flow_btv.shape)}, "
                f"flow_gt_btv.shape={tuple(flow_gt_btv.shape)}"
            )
        view_losses = [
            self._dense_flow_loss(
                pred_flow_btv[:, :, view_idx], flow_gt_btv[:, :, view_idx]
            )
            for view_idx in range(pred_flow_btv.shape[2])
        ]
        return torch.stack(view_losses, dim=0)

    def _motion_aware_dense_flow_loss(
        self,
        *,
        pred_flow_btv: Tensor,
        flow_gt_btv: Tensor,
    ) -> Tensor:
        return self._motion_aware_dense_flow_loss_per_view(
            pred_flow_btv=pred_flow_btv, flow_gt_btv=flow_gt_btv
        ).mean()

    def _motion_aware_dense_flow_loss_per_view(
        self,
        *,
        pred_flow_btv: Tensor,
        flow_gt_btv: Tensor,
    ) -> Tensor:
        # Use gt motion magnitude as weighting signal to avoid background-dominated minima.
        tau = float(self.cfg.motion_aware_flow_threshold)
        moving_weight = float(self.cfg.motion_aware_moving_weight)
        gt_mag = torch.linalg.vector_norm(flow_gt_btv, dim=3)
        moving_mask = gt_mag > tau
        weights = torch.where(
            moving_mask,
            torch.full_like(gt_mag, moving_weight),
            torch.ones_like(gt_mag),
        )
        weights = weights / weights.mean().clamp_min(1e-6)
        channel_weights = weights.unsqueeze(3)

        if self.cfg.flow_loss == "mse":
            diff = (pred_flow_btv - flow_gt_btv).pow(2)
            weighted = diff * channel_weights
            return weighted.mean(dim=(0, 1, 3, 4, 5))
        if self.cfg.flow_loss == "charbonnier":
            eps = self.cfg.flow_charbonnier_eps
            charbonnier = torch.sqrt((pred_flow_btv - flow_gt_btv).pow(2) + eps**2)
            weighted = charbonnier * channel_weights
            return weighted.mean(dim=(0, 1, 3, 4, 5))
        raise ValueError(f"Unsupported flow loss: {self.cfg.flow_loss}")

    def _flow_gradient_loss(self, pred_flow: Tensor, flow_gt: Tensor) -> Tensor:
        """Match the spatial gradient of achieved flow to GT flow (VGGT's grad term).

        pred_flow / flow_gt: [N, 2, H, W].
        """

        def _spatial_grad(x: Tensor) -> tuple[Tensor, Tensor]:
            gx = x[..., :, 1:] - x[..., :, :-1]
            gy = x[..., 1:, :] - x[..., :-1, :]
            return gx, gy

        pgx, pgy = _spatial_grad(pred_flow)
        ggx, ggy = _spatial_grad(flow_gt)
        eps = self.cfg.flow_charbonnier_eps

        def charb(d: Tensor) -> Tensor:
            return torch.sqrt(d.pow(2) + eps * eps)

        return charb(pgx - ggx).mean() + charb(pgy - ggy).mean()

    def _jacobian_tv_loss(self, jacobian: Tensor, rgb: Tensor) -> Tensor:
        """Edge-aware total variation on the jacobian field, against isolated high-|J| pixels.

        jacobian: ``[..., H, W]`` where everything before the trailing ``H, W`` is a
        mix of spatial-batch and channel dims. ``rgb`` is the model input, also
        ``[..., 3, H, W]``. Both share the same spatial-batch size N (= b*t*v); we
        fold each to ``[N, K, H, W]`` so a single per-pixel edge weight ``[N, 1, H, W]``
        broadcasts over the jacobian channels K (= c_dim*s_dim).

        The jacobian carries the view axis inside N (shape ``[b*t*v, c, s, H, W]``),
        whereas ``rgb`` keeps the view axis as a separate dim (``[b*t, v, 3, H, W]``).
        We therefore fold *all* leading dims of rgb (except the color+spatial tail)
        into N as well, which yields the same N and keeps the per-view correspondence.
        """
        h, w = jacobian.shape[-2], jacobian.shape[-1]
        # Fold all jacobian dims except (H, W) into a single map axis: every jacobian
        # channel (c_dim*s_dim) at every spatial-batch entry becomes its own [1,H,W]
        # map. TV is per-channel spatial smoothness, so this is exactly what we want.
        j = jacobian.reshape(-1, h, w).unsqueeze(1)  # [M, 1, H, W], M = b*t*v*c_dim*s_dim

        gx = (j[..., :, 1:] - j[..., :, :-1]).abs()  # [M, 1, H, W-1]
        gy = (j[..., 1:, :] - j[..., :-1, :]).abs()  # [M, 1, H-1, W]

        if self.cfg.jacobian_tv_edge_aware:
            beta = float(self.cfg.jacobian_tv_edge_beta)
            # Fold rgb to [N, 3, H, W] (N = b*t*v) then build a per-pixel edge weight.
            rgb_n = rgb.reshape(-1, *rgb.shape[-3:])  # [N, 3, H, W]
            igx = rgb_n[..., :, 1:] - rgb_n[..., :, :-1]
            igy = rgb_n[..., 1:, :] - rgb_n[..., :-1, :]
            # Mean over color channels -> [N, 1, H, W-1] / [N, 1, H-1, W].
            wx = torch.exp(-beta * igx.abs().mean(dim=-3, keepdim=True))
            wy = torch.exp(-beta * igy.abs().mean(dim=-3, keepdim=True))
            # j was folded as [M, 1, H, W] with M = N * jac_channels. Expand the weight
            # over the jac-channel multiplicity so it broadcasts cleanly.
            n = wx.shape[0]
            rep = j.shape[0] // n
            wx = wx.repeat_interleave(rep, dim=0)
            wy = wy.repeat_interleave(rep, dim=0)
            gx = gx * wx
            gy = gy * wy

        return gx.mean() + gy.mean()

    def _compute_loss(
        self,
        batch,
        namespace="training",
        *,
        collect_diagnostics: bool = True,
    ) -> tuple[
        dict[str, Tensor],
        dict[str, Tensor],
        Tensor,
        JacobianFieldOutput,
        dict[str, Tensor],
        dict[str, float],
    ]:
        timing: dict[str, float] = {}
        t0 = time.perf_counter()
        du = batch["du"]
        rgb = batch["rgb"]
        flow_gt = batch.get("flow")
        tracks = batch.get("tracks")
        flow_gt_btv: Optional[Tensor] = None
        view_ids: Optional[Tensor] = None

        if isinstance(tracks, list) and len(tracks) > 0:
            tracks = {k: torch.stack([t[k] for t in tracks], dim=0) for k in tracks[0]}

        joint_multiview = bool(rgb.ndim == 6 and self._model_supports_joint_multiview())
        rgb, model_du, flow_gt, flow_gt_btv, du, view_ids = self._prepare_model_inputs(
            rgb=rgb,
            du=du,
            flow_gt=flow_gt,
            joint_multiview=joint_multiview,
        )
        timing["flatten_inputs_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        model_output: JacobianFieldOutput = self.model(
            InputObservation(rgb=rgb, view_ids=view_ids),
            InputCommand(du=model_du),
        )
        if joint_multiview:
            model_output = self._flatten_joint_model_output(model_output)
        timing["model_forward_s"] = time.perf_counter() - t0

        losses: dict[str, Tensor] = {}
        loss_metrics: dict[str, Tensor] = {}
        flow_balance_diagnostics: dict[str, Tensor] = {}

        t0 = time.perf_counter()
        if "flow" in self.cfg.supervision:
            assert flow_gt is not None
            balance_mode = str(self.cfg.view_flow_balance_mode).lower()
            use_legacy_view_mean = bool(self.cfg.view_balanced_flow_loss)
            if flow_gt_btv is not None and (balance_mode == "active_pixels" or use_legacy_view_mean):
                pred_flow_btv = rearrange(
                    model_output.optical_flow,
                    "(b t v) c h w -> b t v c h w",
                    b=flow_gt_btv.shape[0],
                    t=flow_gt_btv.shape[1],
                    v=flow_gt_btv.shape[2],
                )
                if balance_mode == "active_pixels":
                    flow_view_losses, active_ratio, view_weights = (
                        self._active_pixel_balanced_flow_loss_per_view(
                            pred_flow_btv=pred_flow_btv,
                            flow_gt_btv=flow_gt_btv,
                        )
                    )
                    losses["flow"] = (flow_view_losses * view_weights).sum()
                    view_names = self._get_view_names(flow_view_losses.shape[0])
                    for view_idx, view_name in enumerate(view_names):
                        safe_view_name = view_name.replace("/", "_")
                        flow_balance_diagnostics[f"flow_active_ratio/view_{safe_view_name}"] = (
                            active_ratio[view_idx].detach()
                        )
                        flow_balance_diagnostics[f"flow_view_weight/view_{safe_view_name}"] = (
                            view_weights[view_idx].detach()
                        )
                elif self.cfg.motion_aware_flow_weighting:
                    flow_view_losses = self._motion_aware_dense_flow_loss_per_view(
                        pred_flow_btv=pred_flow_btv,
                        flow_gt_btv=flow_gt_btv,
                    )
                    losses["flow"] = flow_view_losses.mean()
                elif use_legacy_view_mean:
                    flow_view_losses = self._dense_flow_loss_per_view(
                        pred_flow_btv=pred_flow_btv,
                        flow_gt_btv=flow_gt_btv,
                    )
                    losses["flow"] = flow_view_losses.mean()
                else:
                    flow_view_losses = self._dense_flow_loss_per_view(
                        pred_flow_btv=pred_flow_btv,
                        flow_gt_btv=flow_gt_btv,
                    )
                    losses["flow"] = flow_view_losses.mean()
                if self.cfg.log_flow_per_view:
                    view_names = self._get_view_names(flow_view_losses.shape[0])
                    for view_idx, view_name in enumerate(view_names):
                        safe_view_name = view_name.replace("/", "_")
                        loss_metrics[f"flow/view_{safe_view_name}"] = flow_view_losses[
                            view_idx
                        ]
            else:
                if self.cfg.motion_aware_flow_weighting and flow_gt_btv is not None:
                    pred_flow_btv = rearrange(
                        model_output.optical_flow,
                        "(b t v) c h w -> b t v c h w",
                        b=flow_gt_btv.shape[0],
                        t=flow_gt_btv.shape[1],
                        v=flow_gt_btv.shape[2],
                    )
                    losses["flow"] = self._motion_aware_dense_flow_loss(
                        pred_flow_btv=pred_flow_btv,
                        flow_gt_btv=flow_gt_btv,
                    )
                else:
                    losses["flow"] = self._dense_flow_loss(
                        model_output.optical_flow,
                        flow_gt,
                    )

        if "tracks" in self.cfg.supervision:
            assert tracks is not None
            losses["tracks"] = self._track_loss(model_output, tracks)
        timing["supervision_loss_s"] = time.perf_counter() - t0

        # pmap-style regularization terms (adapted from VGGT point-map loss).
        # All gated behind their weights/flags; default-off -> losses dict unchanged.
        t0 = time.perf_counter()
        pred_flow = model_output.optical_flow
        jacobian = model_output.jacobian
        if self.cfg.flow_gradient_weight > 0 and flow_gt is not None:
            losses["flow_gradient"] = self.cfg.flow_gradient_weight * self._flow_gradient_loss(
                pred_flow, flow_gt
            )
        if self.cfg.jacobian_tv_weight > 0:
            losses["jacobian_tv"] = self.cfg.jacobian_tv_weight * self._jacobian_tv_loss(
                jacobian, rgb
            )
        if (
            self.cfg.predict_uncertainty
            and model_output.flow_confidence is not None
            and flow_gt is not None
        ):
            confidence = model_output.flow_confidence  # positive map, [N, 1, H, W]
            if self.cfg.pmap_confidence_clamp > 0:
                # Cap the confidence used by BOTH aleatoric terms so easy/static
                # pixels cannot inflate conf without bound (see cfg field docs).
                # clamp() zeroes the -log(conf) reward gradient past the cap,
                # which is exactly the intended behavior.
                confidence = confidence.clamp(max=self.cfg.pmap_confidence_clamp)
            eps = self.cfg.flow_charbonnier_eps
            # Per-pixel charbonnier residual averaged over the 2 flow channels -> [N, 1, H, W].
            r = torch.sqrt((pred_flow - flow_gt).pow(2) + eps * eps).mean(dim=-3, keepdim=True)
            aleatoric = (confidence * r).mean() - self.cfg.pmap_uncertainty_weight * torch.log(
                confidence
            ).mean()
            losses["flow_aleatoric"] = aleatoric
        timing["pmap_regularization_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        inverse_action_loss, inverse_action_diagnostics = self._compute_inverse_action_loss(
            model_output,
            du,
            flow_gt,
            tracks,
        )
        if inverse_action_loss is not None:
            losses["inverse_action"] = inverse_action_loss
        timing["inverse_action_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        diagnostics: dict[str, Tensor] = {}
        if collect_diagnostics:
            diagnostics = self._collect_diagnostics(model_output, du, flow_gt, tracks)
            diagnostics.update(inverse_action_diagnostics)
            diagnostics.update(flow_balance_diagnostics)
        timing["diagnostics_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        total_loss = torch.stack(list(losses.values())).sum()
        timing["loss_aggregation_s"] = time.perf_counter() - t0

        return losses, loss_metrics, total_loss, model_output, diagnostics, timing
