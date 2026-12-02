"""Tensor reshaping and flow-image helpers shared by the training tasks."""
from __future__ import annotations

import numpy as np
import torch
from einops import rearrange
from torch import Tensor


def flatten_time_dim(x: Tensor) -> Tensor:
    """[B, T, ...] -> [B*T, ...]"""
    return rearrange(x, "b t ... -> (b t) ...")


@torch.no_grad()
def flow_to_image_with_denom(
    flow: Tensor,
    denom: float,
) -> Tensor:
    """
    HSV color encoding of an optical flow tensor with an EXPLICIT magnitude
    denominator. `flow` shape: (2, H, W) or (N, 2, H, W) float. Returns uint8
    image, shape (3, H, W) or (N, 3, H, W) — matches `torchvision.utils.flow_to_image`'s
    output layout.

    Why: torchvision's `flow_to_image` divides by the per-tensor max-norm,
    which when called per-frame amplifies sub-pixel noise in low-motion
    frames into vivid color artifacts. Passing a constant episode-wide denom
    (e.g., the max-norm over the full episode) keeps low-motion frames dark
    and only "hot" frames look bright.
    """
    if flow.dtype != torch.float:
        flow = flow.float()
    orig_shape = flow.shape
    if flow.ndim == 3:
        flow = flow[None]
    if flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError(f"Expected (2,H,W) or (N,2,H,W), got {tuple(orig_shape)}")
    eps = torch.finfo(flow.dtype).eps
    mag = torch.sqrt((flow ** 2).sum(dim=1)).clamp_min(0)  # (N, H, W)
    ang = torch.atan2(flow[:, 1], flow[:, 0])              # (N, H, W) in (-pi, pi]
    H_chan = ((ang + np.pi) / (2 * np.pi) * 179).clamp(0, 179).to(torch.uint8)
    S_chan = torch.full_like(H_chan, 255)
    V = torch.clamp(mag / max(float(denom), eps), 0.0, 1.0) * 255.0
    V = V.to(torch.uint8)
    hsv_np = torch.stack([H_chan, S_chan, V], dim=-1).cpu().numpy()  # (N, H, W, 3)
    out = np.empty_like(hsv_np)
    import cv2 as _cv2
    for i in range(out.shape[0]):
        out[i] = _cv2.cvtColor(hsv_np[i], _cv2.COLOR_HSV2RGB)
    img = torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()  # (N, 3, H, W) uint8
    if len(orig_shape) == 3:
        img = img[0]
    return img


def flatten_time_view_dim(x: Tensor) -> Tensor:
    """[B, T, V, ...] -> [B*T*V, ...]"""
    return rearrange(x, "b t v ... -> (b t v) ...")


def flatten_batch_view_dim(x: Tensor) -> Tensor:
    """[B, T, V, ...] -> [(B*V), T, ...]; flatten batch and view, keep time."""
    return rearrange(x, "b t v ... -> (b v) t ...")
