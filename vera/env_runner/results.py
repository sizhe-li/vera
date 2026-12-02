"""Display wrapper for the results dict that the simulation runners return."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mediapy as media
import numpy as np

# Results entries that are not metrics: videos, paths, demo names, per-step traces and
# the final step's raw environment state.
NON_METRIC_KEYS = frozenset(
    {
        "videos",
        "all_videos",
        "save_dir",
        "demo_keys",
        "task_success_traces",
        "timing_history",
        "last_info",
        "last_step_index",
        "last_terminated",
        "last_truncated",
    }
)


def format_run_results(results: dict) -> "RunResults":
    """Convert raw run results into a display-ready format with stacked videos and metrics."""
    return RunResults.from_raw(results)


@dataclass
class RunResults:
    """Display-ready run results: stacked videos and metrics."""

    metrics: dict[str, Any]
    videos: dict[str, np.ndarray]  # key -> (n_envs, T, H, W, C)
    save_dir: str | None

    @classmethod
    def from_raw(cls, results: dict) -> "RunResults":
        raw_videos = results.get("videos", {})
        videos: dict[str, np.ndarray] = {}
        for key, frames in raw_videos.items():
            stacked = _stack_video_frames(frames)
            if stacked is not None:
                videos[key] = stacked

        metrics = {key: value for key, value in results.items() if key not in NON_METRIC_KEYS}
        return cls(
            metrics=metrics,
            videos=videos,
            save_dir=results.get("save_dir"),
        )

    def show(
        self,
        fps: int = 5,
        height: int = 252,
        video_keys: list[str] | None = None,
    ) -> None:
        """Print metrics and display all videos."""
        print("─── Metrics ───")
        for key, value in self.metrics.items():
            if value is not None:
                print(f"  {key}: {value}")
        if self.save_dir:
            print(f"  save_dir: {self.save_dir}")

        keys = video_keys or list(self.videos.keys())
        for key in keys:
            if key not in self.videos:
                continue
            print(f"\n─── {key} ───")
            media.show_videos(self.videos[key], fps=fps, height=height)


def _stack_video_frames(frames: list[np.ndarray]) -> np.ndarray | None:
    """Stack (H, W, C) or (n_envs, H, W, C) frames into (n_envs, T, H, W, C), zero-padding smaller frames."""
    if not frames:
        return None
    normalized_frames: list[np.ndarray] = []
    for frame in frames:
        frame_np = np.asarray(frame)
        if frame_np.ndim == 3:
            frame_np = frame_np[None, ...]
        elif frame_np.ndim != 4:
            raise ValueError(
                "Expected video frames with shape (H, W, C) or (N, H, W, C), "
                f"got {frame_np.shape}"
            )
        normalized_frames.append(frame_np)

    target_h = max(frame.shape[1] for frame in normalized_frames)
    target_w = max(frame.shape[2] for frame in normalized_frames)
    n_envs = normalized_frames[0].shape[0]
    n_channels = normalized_frames[0].shape[3]
    dtype = normalized_frames[0].dtype

    out = np.zeros(
        (n_envs, len(frames), target_h, target_w, n_channels),
        dtype=dtype,
    )
    for timestep, frame in enumerate(normalized_frames):
        height, width = frame.shape[1], frame.shape[2]
        if height == target_h and width == target_w:
            out[:, timestep] = frame
        else:
            out[:, timestep, :height, :width] = frame
    return out
