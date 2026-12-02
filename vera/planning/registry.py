"""
Motion planner factory: builds inference-only world model adapters (e.g. WAN)
without putting them in the training algorithm registry. Trainable planners
(e.g. dfot_motion_policy_joint) are still built via the algorithm registry.
"""

from typing import Any
import torch


_WAN_BIDIR_NAMES = ("wan_t2v", "wan_i2v")


def _build_motion_track_config(algo_cfg: Any):
    """MotionTrackConfig for the WAN planning pipeline."""
    from vera.planning.wan_pipeline import MotionTrackConfig

    tracker_cfg = algo_cfg.get("tracker", {}) if hasattr(algo_cfg, "get") else {}
    alltracker_cfg = (
        algo_cfg.get("alltracker", {}) if hasattr(algo_cfg, "get") else {}
    )
    cotracker_cfg = (
        algo_cfg.get("cotracker", {}) if hasattr(algo_cfg, "get") else {}
    )
    return MotionTrackConfig(
        backend=str(tracker_cfg.get("backend", "alltracker")),
        enabled=bool(
            tracker_cfg.get("enabled", alltracker_cfg.get("enabled", True))
        ),
        return_visualization=bool(
            tracker_cfg.get(
                "return_visualization",
                alltracker_cfg.get("return_visualization", True),
            )
        ),
        chunk_size=alltracker_cfg.get("chunk_size", None),
        rate=int(alltracker_cfg.get("rate", 2)),
        query_frame=int(alltracker_cfg.get("query_frame", 0)),
        inference_iters=int(alltracker_cfg.get("inference_iters", 4)),
        conf_thr=float(alltracker_cfg.get("conf_thr", 0.60)),
        bkg_opacity=float(alltracker_cfg.get("bkg_opacity", 0.0)),
        temporal_stride=int(alltracker_cfg.get("temporal_stride", 1)),
        cotracker_model_name=str(
            cotracker_cfg.get("model_name", "cotracker3_offline")
        ),
        cotracker_grid_size=int(cotracker_cfg.get("grid_size", 15)),
    )


def build_motion_planner(
    name: str,
    algo_cfg: Any,
    device: str | torch.device = "cuda:0",
    *,
    config_path: str | None = None,
    ckpt_path: str | None = None,
):
    """
    Build a motion planner instance from config.

    - ``"wan_t2v"`` / ``"wan_i2v"``: bidirectional ``WanAllTrackerPipeline``
      (existing 14B / 1.3B path), optionally with runtime AllTracker motion
      tracks.
    - Any other name: return ``None``; caller should use
      ``resolve_algorithm_instance(algo_cfg)``.
    """
    if name in _WAN_BIDIR_NAMES:
        from vera.planning.wan_pipeline import WanAllTrackerPipeline

        motion_track_config = _build_motion_track_config(algo_cfg)
        if config_path is not None:
            return WanAllTrackerPipeline.from_config(
                config_path,
                ckpt_path=ckpt_path,
                device=device,
                motion_track_config=motion_track_config,
            )
        return WanAllTrackerPipeline(
            algo_cfg,
            ckpt_path=ckpt_path,
            device=device,
            motion_track_config=motion_track_config,
        )
    return None
