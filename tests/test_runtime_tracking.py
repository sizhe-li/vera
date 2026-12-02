"""Tracker selection and track drawing on CPU, with stub tracker models (no weights)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vera.planning.registry import _build_motion_track_config
from vera.planning.wan_pipeline import MotionTrackConfig, WanAllTrackerPipeline
from vera.policy.motion_policy_droid_native import (
    MotionPolicyDroidNative,
    MotionPolicyDroidNativeCfg,
)
from vera.policy.motion_policy_types import ControllerCfg, DynamicsCfg, PlannerCfg
from vera.tracking import cotracker_inference, megaflow_inference
from vera.tracking.cotracker_inference import CoTrackerInference
from vera.tracking.megaflow_inference import MegaFlowConfig, MegaFlowInference
from vera.tracking.tracker_backends import build_motion_tracker, tracker_backend_from_cfg

B, T, H, W = 1, 3, 16, 16


def _video():
    return torch.rand(B, T, 3, H, W)


def test_backend_read_from_planner_and_pipeline_configs():
    assert tracker_backend_from_cfg(PlannerCfg(tracker_backend="cotracker")) == "cotracker"
    assert tracker_backend_from_cfg(MotionTrackConfig(backend="cotracker")) == "cotracker"
    track_cfg = _build_motion_track_config({"tracker": {"backend": "megaflow"}})
    assert tracker_backend_from_cfg(track_cfg) == "megaflow"
    assert tracker_backend_from_cfg(SimpleNamespace()) == "alltracker"


@pytest.mark.parametrize(
    "backend, cls", [("cotracker", CoTrackerInference), ("megaflow", MegaFlowInference)]
)
def test_build_motion_tracker_follows_motion_track_config(backend, cls):
    tracker = build_motion_tracker(MotionTrackConfig(backend=backend), device="cpu")
    assert isinstance(tracker, cls)
    assert tracker.backend == backend


def _pipeline(track_cfg):
    pipeline = WanAllTrackerPipeline.__new__(WanAllTrackerPipeline)
    pipeline._device = torch.device("cpu")
    pipeline._motion_track_config = track_cfg
    pipeline._motion_tracker = None
    return pipeline


def test_pipeline_reports_the_tracker_it_built():
    pipeline = _pipeline(MotionTrackConfig(backend="cotracker"))
    assert pipeline.motion_tracker_backend() == "cotracker"
    assert isinstance(pipeline._motion_tracker, CoTrackerInference)
    assert _pipeline(MotionTrackConfig(enabled=False)).motion_tracker_backend() is None


def test_droid_tracker_swap_rebuilds_the_planning_tracker():
    policy = MotionPolicyDroidNative.__new__(MotionPolicyDroidNative)
    policy.cfg = MotionPolicyDroidNativeCfg(
        name="motion_policy_droid_native", motion_planner=PlannerCfg(),
        dynamics_model=DynamicsCfg(), controller=ControllerCfg(), context_frames=9,
    )
    policy.motion_planner = _pipeline(MotionTrackConfig(backend="alltracker"))
    policy._feedback_tracker = None
    policy._debug_dump_run_dir = None

    applied = policy.configure_runtime(tracker_backend="cotracker", cotracker_grid_size=10)

    assert applied["tracker"]["tracker_built"] == "cotracker"
    tracker = policy.motion_planner._motion_tracker
    assert isinstance(tracker, CoTrackerInference) and tracker.config.grid_size == 10


def _record_draw_calls(monkeypatch, module):
    calls = []
    draw = module.draw_pts_gpu

    def recording_draw(rgbs, trajs, visibs, *args, **kwargs):
        calls.append((rgbs.device, trajs.device, visibs.device, visibs.dtype))
        return draw(rgbs, trajs, visibs, *args, **kwargs)

    monkeypatch.setattr(module, "draw_pts_gpu", recording_draw)
    return calls


def _grid_tracks(n=8):
    xy = torch.stack([torch.linspace(0, W - 1, n), torch.linspace(0, H - 1, n)], dim=-1)
    return xy.expand(B, T, n, 2).clone()


@pytest.mark.parametrize("dtype", [torch.bool, torch.float32])
@pytest.mark.parametrize("trailing_dim", [False, True])
def test_cotracker_draws_with_float_or_bool_visibility(monkeypatch, dtype, trailing_dim):
    tracks = _grid_tracks()
    visibility = (torch.arange(tracks.shape[2]) % 2 == 0).expand(B, T, -1).to(dtype)
    if trailing_dim:
        visibility = visibility[..., None]
    tracker = CoTrackerInference(device="cpu")
    monkeypatch.setattr(tracker, "_load_model", lambda: lambda video, grid_size: (tracks, visibility))
    calls = _record_draw_calls(monkeypatch, cotracker_inference)

    out = tracker.infer(_video(), return_visualization=True)

    assert out.visualization.shape == (B, T, H, W, 3)
    assert calls and all(c[3] == torch.bool and c[0] == c[1] == c[2] for c in calls)


class _StubMegaFlow:
    def forward_track(self, video, num_reg_refine):
        flow = torch.zeros(video.shape[0], video.shape[1], 2, video.shape[-2], video.shape[-1])
        flow[:, 1:, 0] = 200.0  # beyond vis_flow_mag_thresh, so these pixels count as not visible
        return {"flow_final": flow}


@pytest.mark.parametrize("vis_from_flow_mag", [False, True])
def test_megaflow_draws_with_its_float_visibility(monkeypatch, vis_from_flow_mag):
    tracker = MegaFlowInference(MegaFlowConfig(vis_from_flow_mag=vis_from_flow_mag), device="cpu")
    monkeypatch.setattr(tracker, "_load_model", _StubMegaFlow)
    calls = _record_draw_calls(monkeypatch, megaflow_inference)

    out = tracker.infer(_video(), return_visualization=True)

    assert out.visualization.shape == (B, T, H, W, 3)
    assert calls and all(c[3] == torch.bool and c[0] == c[1] == c[2] for c in calls)
    assert bool((out.motion_tracks.vis_tgt > 0.5).all()) == (not vis_from_flow_mag)
