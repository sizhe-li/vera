from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


def xy_to_idx_tensor(xy: torch.Tensor, height: int, width: int) -> torch.Tensor:
    xy_round = torch.round(xy).long()
    x = xy_round[..., 0].clamp(0, width - 1)
    y = xy_round[..., 1].clamp(0, height - 1)
    return y * width + x


def get_2d_colors(xys: np.ndarray, height: int, width: int) -> np.ndarray:
    """Generate deterministic RGB colors from 2D pixel coordinates.

    This avoids importing AllTracker's visualization helpers, which require
    `skimage` even though inference itself does not.
    """
    if xys.ndim != 2 or xys.shape[1] != 2:
        raise ValueError(f"Expected [N, 2] coordinates, got {xys.shape}")
    x_norm = np.clip(xys[:, 0] / max(width - 1, 1), 0.0, 1.0)
    y_norm = np.clip(xys[:, 1] / max(height - 1, 1), 0.0, 1.0)
    colors = np.stack(
        [x_norm, y_norm, 1.0 - 0.5 * (x_norm + y_norm)],
        axis=-1,
    )
    return np.clip(colors * 255.0, 0.0, 255.0).astype(np.uint8)


def to_pixel_video(video: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Coerce video to [B, T, 3, H, W] float32 in [0, 255] on `device`."""
    if video.ndim != 5 or video.shape[2] != 3:
        raise ValueError(
            "Expected video with shape [B, T, 3, H, W] in [0, 1], [-1, 1], "
            f"or [0, 255], got {tuple(video.shape)}"
        )
    video = video.to(device=device, dtype=torch.float32)
    min_val = float(video.min().item())
    max_val = float(video.max().item())
    if min_val >= 0.0 and max_val <= 1.0 + 1e-6:
        return video * 255.0
    if min_val >= -1.0 - 1e-6 and max_val <= 1.0 + 1e-6:
        return (video.clamp(-1.0, 1.0) + 1.0) * 127.5
    return video.clamp(0.0, 255.0)


@dataclass
class RuntimeMotionTracks:
    """Backend-neutral sparse motion tracks for policy inference."""

    xy_src: torch.Tensor
    xy_tgt: torch.Tensor
    vis_src: torch.Tensor
    vis_tgt: torch.Tensor
    idx_src: torch.Tensor
    idx_tgt: torch.Tensor
    image_size: tuple[int, int]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def disp(self) -> torch.Tensor:
        return (self.xy_tgt - self.xy_src).float()

    @property
    def valid(self) -> torch.Tensor:
        return ((self.vis_src > 0.5) & (self.vis_tgt > 0.5)).float()

    def as_policy_dict(self) -> dict[str, Any]:
        return {
            "xy_src": self.xy_src,
            "xy_tgt": self.xy_tgt,
            "disp": self.disp,
            "valid": self.valid,
            "idx_src": self.idx_src,
            "idx_tgt": self.idx_tgt,
            "image_size": self.image_size,
            "meta": dict(self.meta),
        }

    def with_x_offset(
        self,
        x_offset: int,
        image_size: tuple[int, int],
        *,
        view_key: str | None = None,
        view_index: int | None = None,
    ) -> "RuntimeMotionTracks":
        height, width = image_size
        xy_src = self.xy_src.clone()
        xy_tgt = self.xy_tgt.clone()
        xy_src[..., 0] += float(x_offset)
        xy_tgt[..., 0] += float(x_offset)
        meta = dict(self.meta)
        if view_key is not None:
            meta["view_key"] = view_key
        if view_index is not None:
            meta["view_index"] = int(view_index)
        meta["x_offset"] = int(x_offset)
        return RuntimeMotionTracks(
            xy_src=xy_src,
            xy_tgt=xy_tgt,
            vis_src=self.vis_src.clone(),
            vis_tgt=self.vis_tgt.clone(),
            idx_src=xy_to_idx_tensor(xy_src, height, width),
            idx_tgt=xy_to_idx_tensor(xy_tgt, height, width),
            image_size=image_size,
            meta=meta,
        )


@dataclass
class TrackerInferenceOutput:
    motion_tracks: RuntimeMotionTracks
    visualization: torch.Tensor | None = None
    per_view_outputs: list["TrackerInferenceOutput"] | None = None


def merge_runtime_tracks_across_views(
    tracks: list[RuntimeMotionTracks],
    *,
    view_widths: list[int],
    view_keys: list[str] | None = None,
) -> RuntimeMotionTracks:
    if not tracks:
        raise ValueError("Expected at least one RuntimeMotionTracks to merge")
    if len(tracks) != len(view_widths):
        raise ValueError(
            f"tracks/view_widths mismatch: {len(tracks)} vs {len(view_widths)}"
        )
    if view_keys is not None and len(view_keys) != len(tracks):
        raise ValueError(
            f"tracks/view_keys mismatch: {len(tracks)} vs {len(view_keys)}"
        )

    height = int(tracks[0].image_size[0])
    total_width = int(sum(int(width) for width in view_widths))
    adjusted_tracks: list[RuntimeMotionTracks] = []
    x_offset = 0
    for view_index, track in enumerate(tracks):
        if int(track.image_size[0]) != height:
            raise ValueError(
                "All per-view track tensors must share the same height for stitching"
            )
        expected_width = int(view_widths[view_index])
        if int(track.image_size[1]) != expected_width:
            raise ValueError(
                f"Per-view track width mismatch at index {view_index}: "
                f"expected {expected_width}, got {int(track.image_size[1])}"
            )
        adjusted_tracks.append(
            track.with_x_offset(
                x_offset,
                (height, total_width),
                view_key=None if view_keys is None else view_keys[view_index],
                view_index=view_index,
            )
        )
        x_offset += expected_width

    meta = dict(adjusted_tracks[0].meta)
    meta["view_widths"] = [int(width) for width in view_widths]
    if view_keys is not None:
        meta["view_keys"] = list(view_keys)
    meta["per_view_track_counts"] = [
        int(track.xy_src.shape[2]) for track in adjusted_tracks
    ]
    return RuntimeMotionTracks(
        xy_src=torch.cat([track.xy_src for track in adjusted_tracks], dim=2),
        xy_tgt=torch.cat([track.xy_tgt for track in adjusted_tracks], dim=2),
        vis_src=torch.cat([track.vis_src for track in adjusted_tracks], dim=2),
        vis_tgt=torch.cat([track.vis_tgt for track in adjusted_tracks], dim=2),
        idx_src=torch.cat([track.idx_src for track in adjusted_tracks], dim=2),
        idx_tgt=torch.cat([track.idx_tgt for track in adjusted_tracks], dim=2),
        image_size=(height, total_width),
        meta=meta,
    )


def stitch_view_visualizations(visualizations: list[torch.Tensor]) -> torch.Tensor | None:
    if not visualizations:
        return None
    return torch.cat(visualizations, dim=3)
