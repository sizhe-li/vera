from __future__ import annotations

from dataclasses import dataclass

import torch

from vera.tracking.track_drawing import draw_pts_gpu

from vera.tracking.runtime_motion_tracks import (
    RuntimeMotionTracks,
    TrackerInferenceOutput,
    get_2d_colors,
    to_pixel_video,
    xy_to_idx_tensor,
)


@dataclass
class CoTrackerConfig:
    model_name: str = "cotracker3_offline"
    grid_size: int = 15


class CoTrackerInference:
    """Thin wrapper around CoTracker for in-memory videos."""

    backend = "cotracker"

    def __init__(
        self,
        config: CoTrackerConfig | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.config = config or CoTrackerConfig()
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        model = torch.hub.load(
            "facebookresearch/co-tracker",
            self.config.model_name,
        ).to(self.device)
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.eval()
        self._model = model
        return model

    def _to_runtime_tracks(
        self,
        tracks: torch.Tensor,
        visibility: torch.Tensor,
        image_size: tuple[int, int],
    ) -> RuntimeMotionTracks:
        height, width = image_size
        tracks = tracks.float().detach().cpu()
        visibility = visibility.float().detach().cpu()
        if visibility.ndim == 4 and visibility.shape[-1] == 1:
            visibility = visibility[..., 0]
        xy_src = tracks[:, :-1].float()
        xy_tgt = tracks[:, 1:].float()
        vis_src = visibility[:, :-1].float()
        vis_tgt = visibility[:, 1:].float()
        return RuntimeMotionTracks(
            xy_src=xy_src,
            xy_tgt=xy_tgt,
            vis_src=vis_src,
            vis_tgt=vis_tgt,
            idx_src=xy_to_idx_tensor(xy_src, height, width),
            idx_tgt=xy_to_idx_tensor(xy_tgt, height, width),
            image_size=image_size,
            meta={
                "tracker_backend": "cotracker",
                "model_name": self.config.model_name,
                "grid_size": int(self.config.grid_size),
            },
        )

    @torch.no_grad()
    def infer(
        self,
        video: torch.Tensor,
        return_visualization: bool = True,
    ) -> TrackerInferenceOutput:
        if video.shape[1] < 2:
            raise ValueError("CoTracker requires at least 2 frames")
        pixel_video = to_pixel_video(video, self.device)
        image_size = (int(pixel_video.shape[-2]), int(pixel_video.shape[-1]))
        model = self._load_model()
        pred_tracks, pred_visibility = model(
            pixel_video,
            grid_size=int(self.config.grid_size),
        )
        runtime_tracks = self._to_runtime_tracks(
            tracks=pred_tracks,
            visibility=pred_visibility,
            image_size=image_size,
        )
        visualization = None
        if return_visualization:
            vis_videos = []
            visibility = pred_visibility
            if visibility.ndim == 4 and visibility.shape[-1] == 1:
                visibility = visibility[..., 0]
            # draw_pts_gpu indexes the tracks with this mask on the frames' device
            visibility = (visibility > 0.5).to(pixel_video.device)
            pred_tracks_cpu = pred_tracks.detach().cpu().float()
            for batch_idx in range(pixel_video.shape[0]):
                xy0 = pred_tracks_cpu[batch_idx, 0].numpy()
                colors = get_2d_colors(xy0, image_size[0], image_size[1])
                vis_np = draw_pts_gpu(
                    pixel_video[batch_idx],
                    pred_tracks_cpu[batch_idx].to(pixel_video.device),
                    visibility[batch_idx],
                    colors,
                    rate=2,
                    bkg_opacity=0.0,
                )
                visualization = torch.from_numpy(vis_np)
                vis_videos.append(visualization)
            visualization = torch.stack(vis_videos, dim=0)
        return TrackerInferenceOutput(
            motion_tracks=runtime_tracks,
            visualization=visualization,
        )
