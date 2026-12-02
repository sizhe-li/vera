"""View layout, resizing and per-view masks for MotionPolicy."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from einops import rearrange
from torch import Tensor

from vera.utils.transforms import resize_flow

from .base_policy import PolicyObservation


class MotionPolicyMultiviewMixin:
    @staticmethod
    def _resolve_view_widths(
        total_width: int,
        view_widths: list[int] | None = None,
        view_count: int | None = None,
    ) -> list[int]:
        if view_widths is not None and len(view_widths) > 1:
            base = np.asarray(view_widths, dtype=np.float64)
        elif view_count is not None and view_count > 1:
            base = np.ones(view_count, dtype=np.float64)
        else:
            return [int(total_width)]

        base = np.maximum(base, 1.0)
        scaled = np.ones(len(base), dtype=np.int64)
        remaining = int(total_width) - int(scaled.sum())
        if remaining > 0:
            weights = base / base.sum()
            raw_extra = weights * remaining
            extra = np.floor(raw_extra).astype(np.int64)
            scaled += extra
            leftover = remaining - int(extra.sum())
            if leftover > 0:
                order = np.argsort(-(raw_extra - extra))
                for idx in order[:leftover]:
                    scaled[idx] += 1
        scaled[-1] += int(total_width) - int(scaled.sum())
        if np.any(scaled <= 0):
            raise ValueError(
                f"Invalid multiview width allocation: total_width={total_width}, scaled={scaled.tolist()}"
            )
        return [int(v) for v in scaled.tolist()]

    @staticmethod
    def _split_along_width(x: Tensor, widths: list[int]) -> list[Tensor]:
        if sum(widths) != int(x.shape[-1]):
            raise ValueError(
                f"Width split mismatch: sum(widths)={sum(widths)} tensor_width={int(x.shape[-1])}"
            )
        splits = []
        start = 0
        for width in widths:
            end = start + int(width)
            splits.append(x[..., start:end])
            start = end
        return splits

    @staticmethod
    def _obs_view_count(obs: PolicyObservation) -> int:
        if obs.view_widths is not None and len(obs.view_widths) > 0:
            return len(obs.view_widths)
        if obs.view_keys is not None and len(obs.view_keys) > 0:
            return len(obs.view_keys)
        return 1

    def _resolve_control_view_indices(self, obs: PolicyObservation) -> list[int]:
        num_views = self._obs_view_count(obs)
        if self.cfg.control_view_keys is None or num_views <= 1:
            return list(range(num_views))
        if obs.view_keys is None or len(obs.view_keys) == 0:
            raise ValueError(
                "control_view_keys requires PolicyObservation.view_keys for multiview control"
            )

        resolved: list[int] = []
        missing: list[str] = []
        for key in self.cfg.control_view_keys:
            if key in obs.view_keys:
                resolved.append(obs.view_keys.index(key))
            else:
                missing.append(key)
        if missing:
            raise ValueError(
                f"Unknown control_view_keys {missing}; available views: {obs.view_keys}"
            )
        if not resolved:
            raise ValueError("control_view_keys resolved to an empty control view set")
        return sorted(set(resolved))

    @staticmethod
    def _view_widths_for_layout(
        total_width: int,
        obs: PolicyObservation,
    ) -> list[int]:
        return MotionPolicyMultiviewMixin._resolve_view_widths(
            total_width=total_width,
            view_widths=obs.view_widths,
            view_count=MotionPolicyMultiviewMixin._obs_view_count(obs),
        )

    @staticmethod
    def _pixel_mask_for_view_indices(
        height: int,
        view_widths: list[int],
        selected_view_indices: list[int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        width_mask = torch.zeros(sum(view_widths), device=device, dtype=dtype)
        start = 0
        selected = set(int(idx) for idx in selected_view_indices)
        for view_index, view_width in enumerate(view_widths):
            end = start + int(view_width)
            if view_index in selected:
                width_mask[start:end] = 1.0
            start = end
        return width_mask.unsqueeze(0).expand(int(height), -1).reshape(-1)

    def _control_motion_mask(
        self,
        obs: PolicyObservation,
        height: int,
        view_widths: list[int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        pixel_mask = self._pixel_mask_for_view_indices(
            height,
            view_widths,
            self._resolve_control_view_indices(obs),
            device=device,
            dtype=dtype,
        )
        return pixel_mask.repeat_interleave(2)

    def _control_track_mask(
        self,
        obs: PolicyObservation,
        x_coords: Tensor,
        view_widths: list[int],
    ) -> Tensor:
        if len(view_widths) <= 1:
            return torch.ones_like(x_coords, dtype=torch.float32)
        mask = torch.zeros_like(x_coords, dtype=torch.float32)
        start = 0
        selected = set(self._resolve_control_view_indices(obs))
        for view_index, view_width in enumerate(view_widths):
            end = start + int(view_width)
            if view_index == len(view_widths) - 1:
                view_mask = (x_coords >= float(start)) & (x_coords <= float(end))
            else:
                view_mask = (x_coords >= float(start)) & (x_coords < float(end))
            if view_index in selected:
                mask = torch.where(view_mask, torch.ones_like(mask), mask)
            start = end
        return mask

    def _source_view_widths_for_obs(
        self,
        obs: PolicyObservation,
        total_width: int,
    ) -> list[int]:
        return self._resolve_view_widths(
            total_width=total_width,
            view_widths=obs.view_widths,
            view_count=self._obs_view_count(obs),
        )

    def _planner_view_widths(self, obs: PolicyObservation, canvas_width: int) -> list[int]:
        """True per-view widths handed to the planner for tracking the dream output.

        When the client declares ``view_widths`` we pass them LITERALLY — their sum may be smaller
        than the model's padded canvas (a cross-embodiment model concatenates the real views then black-pads up
        to its canvas width). The planner crops that pad before tracking, so the tracker and the
        Jacobian separate views by the real geometry instead of stretching the widths across the pad
        (e.g. [288,288] instead of [128,128]). Falls back to the resolved split when view_widths
        is unavailable (single-view / unknown layout)."""
        if obs.view_widths is not None and len(obs.view_widths) > 1:
            return [int(w) for w in obs.view_widths]
        return self._source_view_widths_for_obs(obs, canvas_width)

    def _dynamics_view_widths(self, num_views: int) -> list[int]:
        return [int(self.image_size_dynamics_model[1])] * max(int(num_views), 1)

    def _concat_dynamics_size(self, num_views: int) -> Tuple[int, int]:
        dyn_h, dyn_w = self.image_size_dynamics_model
        return (int(dyn_h), int(dyn_w) * max(int(num_views), 1))

    @staticmethod
    def _map_x_between_view_layouts(
        x: Tensor,
        source_view_widths: list[int],
        target_view_widths: list[int],
    ) -> Tensor:
        if len(source_view_widths) != len(target_view_widths):
            raise ValueError(
                "source_view_widths and target_view_widths must have the same length"
            )

        mapped = torch.zeros_like(x)
        source_offsets = np.cumsum([0, *source_view_widths[:-1]])
        target_offsets = np.cumsum([0, *target_view_widths[:-1]])
        for idx, (src_off, src_w, tgt_off, tgt_w) in enumerate(
            zip(source_offsets, source_view_widths, target_offsets, target_view_widths)
        ):
            upper = src_off + src_w
            if idx == len(source_view_widths) - 1:
                mask = (x >= float(src_off)) & (x <= float(upper))
            else:
                mask = (x >= float(src_off)) & (x < float(upper))
            local_x = (x - float(src_off)).clamp(0.0, max(float(src_w) - 1.0, 0.0))
            scale_x = float(tgt_w) / max(float(src_w), 1.0)
            mapped_view = float(tgt_off) + local_x * scale_x
            mapped = torch.where(mask, mapped_view, mapped)
        return mapped

    def _resize_multiview_rgb(
        self,
        rgb: Tensor,
        source_view_widths: list[int],
    ) -> Tuple[Tensor, list[int]]:
        target_h = int(self.image_size_dynamics_model[0])
        target_view_widths = self._dynamics_view_widths(len(source_view_widths))
        rgb_views = self._split_along_width(rgb, source_view_widths)
        resized_views = [
            torch.nn.functional.interpolate(
                view.to(self.device),
                size=(target_h, target_view_widths[idx]),
                mode="bilinear",
            )
            for idx, view in enumerate(rgb_views)
        ]
        return torch.cat(resized_views, dim=-1), target_view_widths

    def _resize_multiview_flow(
        self,
        flow: Tensor,
        source_view_widths: list[int],
        target_view_widths: list[int],
    ) -> Tensor:
        target_h = int(self.image_size_dynamics_model[0])
        flow_views = self._split_along_width(flow, source_view_widths)
        resized_views = [
            resize_flow(flow_view, target_h, target_view_widths[idx])
            for idx, flow_view in enumerate(flow_views)
        ]
        return torch.cat(resized_views, dim=-1)

    def _resolve_view_ids(
        self, view_keys: list[str] | None, num_views: int
    ) -> Tensor | None:
        """Map client-side `view_keys` to training-time view embedding ids.

        Default: None (model-side default of all-zeros applies, i.e. view 0).
        Subclasses with view-embedding-aware dynamics (e.g. DROID) must
        override this so each camera gets the embedding it was trained under.
        """
        return None

    def _resize(self, rgb: np.ndarray, size: Tuple[int, int]) -> Tensor:
        if rgb.ndim == 3:
            rgb = rgb[np.newaxis]
        x = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(self.device)
        # F.interpolate(bilinear, align_corners=None) is NOT a true no-op even
        # when target size == input size — it resamples at pixel-center
        # coordinates and subtly smooths the input. Short-circuit that case so
        # the server path matches the in-process path (which loads frames at
        # model resolution and passes them through without any resize).
        if int(x.shape[-2]) == int(size[0]) and int(x.shape[-1]) == int(size[1]):
            return x
        # Match TRAINING (and the server path's _resize_context_rgb:1881-1889): a
        # multiview canvas at the right height but NARROWER than the planner width is
        # BLACK-PADDED on the RIGHT (view_pad_position=right), NOT stretched. The cross-embodiment
        # model saw allegro's three 128px views (=384) padded to 576 with the right
        # slot black; bilinear-stretching to 576 distorts each view ~1.5x and (after
        # the dream's sum(view_widths) crop) scrambles the view split fed to the
        # tracker/Jacobian -> inconsistent per-step du -> oscillatory, non-accumulating
        # motion. Only the in-process joint path reaches here with W<target (the server
        # path already pads via _resize_context_rgb); short-circuit above keeps the
        # matched-size case (including 384-wide inputs) untouched.
        if int(x.shape[-2]) == int(size[0]) and int(x.shape[-1]) < int(size[1]):
            pad = torch.zeros(
                (x.shape[0], x.shape[1], int(size[0]), int(size[1])),
                dtype=x.dtype, device=x.device,
            )
            pad[..., : int(x.shape[-1])] = x
            return pad
        return torch.nn.functional.interpolate(x, size=size, mode="bilinear")

    def _resize_context_rgb(self, context_rgb: np.ndarray) -> Tensor:
        """Convert client-owned RGB context to planner-sized [B, T, C, H, W]."""
        rgb = np.asarray(context_rgb)
        if rgb.ndim == 4:
            rgb = rgb[np.newaxis]
        if rgb.ndim != 5 or rgb.shape[-1] != 3:
            raise ValueError(
                "context_rgb must have shape [T,H,W,3] or [B,T,H,W,3], "
                f"got {tuple(rgb.shape)}"
            )
        if rgb.dtype == np.uint8:
            rgb = rgb.astype(np.float32) / 255.0
        elif not np.issubdtype(rgb.dtype, np.floating) or rgb.dtype != np.float32:
            rgb = rgb.astype(np.float32)

        x = torch.from_numpy(rgb).permute(0, 1, 4, 2, 3).to(self.device)
        B, T, C, H, W = x.shape
        if int(H) == int(self.image_size_motion_planner[0]) and int(W) == int(
            self.image_size_motion_planner[1]
        ):
            return x
        x_flat = rearrange(x, "b t c h w -> (b t) c h w")
        target_h, target_w = int(self.image_size_motion_planner[0]), int(self.image_size_motion_planner[1])
        _, _, H_, W_ = x_flat.shape
        if int(H_) == target_h and int(W_) < target_w:
            # Match TRAINING: a multiview canvas narrower than the planner width is BLACK-PADDED on
            # the RIGHT (view_pad_position=right), NOT stretched — e.g. the cross-embodiment model sees mimicgen's
            # 2-view 256-wide context padded to 576, with the 3rd view slot black. Stretching would
            # horizontally distort the image away from the training distribution.
            pad = torch.zeros((x_flat.shape[0], x_flat.shape[1], target_h, target_w),
                              dtype=x_flat.dtype, device=x_flat.device)
            pad[..., :W_] = x_flat
            x_flat = pad
        else:
            x_flat = torch.nn.functional.interpolate(
                x_flat, size=self.image_size_motion_planner, mode="bilinear",
            )
        return rearrange(x_flat, "(b t) c h w -> b t c h w", b=B, t=T)
