"""Frame sampling, view layout and the action targets of the dataset core, on small arrays."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vera.datasets.base import DatasetConfig
from vera.datasets.core import actions
from vera.datasets.core.frame_sampler import FrameSamplerConfig, sample_frame_indices
from vera.datasets.core.layout import apply_layout, pad_to_width, pad_views


# ---------------------------------------------------------------------------
# frame sampler
# ---------------------------------------------------------------------------
def test_stride_follows_fps_ratio_or_explicit_stride():
    assert FrameSamplerConfig(n_frames=4, source_fps=30, target_fps=10).stride() == 3
    assert FrameSamplerConfig(n_frames=4, source_fps=30).stride() == 1
    assert FrameSamplerConfig(n_frames=4, source_fps=30, target_fps=10, temporal_stride=2).stride() == 2
    with pytest.raises(ValueError, match="integer multiple"):
        FrameSamplerConfig(n_frames=4, source_fps=30, target_fps=7).stride()


@pytest.mark.parametrize(
    "kwargs",
    [dict(n_frames=0), dict(n_frames=4, trim_mode="middle"), dict(n_frames=4, pad_mode="loop")],
)
def test_sampler_config_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        FrameSamplerConfig(**kwargs)


@pytest.mark.parametrize(
    "num_src,trim_mode,pad_mode,expected",
    [
        (20, "first_chunk", "pad_last", [0, 4, 7, 11]),
        (20, "window", "pad_last", [0, 4, 7, 11]),
        (20, "random_cut", "pad_last", [0, 4, 7, 11]),  # rng=None starts at 0
        (20, "speedup", "pad_last", [0, 6, 13, 19]),
        (12, "random_cut", "pad_last", [0, 4, 7, 11]),  # exact fit
        (6, "random_cut", "pad_last", [0, 4, 5, 5]),  # too short: repeat the last frame
        (6, "random_cut", "slowdown", [0, 2, 3, 5]),  # too short: stretch the clip
    ],
)
def test_sampled_indices(num_src, trim_mode, pad_mode, expected):
    cfg = FrameSamplerConfig(
        n_frames=4, source_fps=30, target_fps=10, trim_mode=trim_mode, pad_mode=pad_mode
    )
    idx = sample_frame_indices(num_src, cfg)
    assert idx.dtype == np.int64
    assert idx.tolist() == expected


def test_short_clip_with_discard_raises():
    cfg = FrameSamplerConfig(n_frames=4, source_fps=30, target_fps=10, pad_mode="discard")
    with pytest.raises(ValueError, match="too short"):
        sample_frame_indices(6, cfg)
    with pytest.raises(ValueError):
        sample_frame_indices(0, cfg)


def test_random_cut_keeps_the_window_shape_inside_the_clip():
    cfg = FrameSamplerConfig(n_frames=4, source_fps=30, target_fps=10)
    rng = np.random.default_rng(0)
    starts = set()
    for _ in range(200):
        idx = sample_frame_indices(20, cfg, rng=rng)
        assert (idx - idx[0]).tolist() == [0, 4, 7, 11]
        assert 0 <= idx[0] and idx[-1] <= 19
        starts.add(int(idx[0]))
    assert starts == set(range(9))


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------
def _views(n=2, T=3, C=2, H=4, W=5):
    g = torch.Generator().manual_seed(0)
    return [torch.rand(T, C, H, W, generator=g) for _ in range(n)]


def test_tiled_is_the_width_concatenation_of_separate():
    views = _views()
    separate = apply_layout(views, "separate")
    tiled = apply_layout(views, "tiled")
    assert separate.shape == (3, 2, 2, 4, 5)
    assert tiled.shape == (3, 2, 4, 10)
    assert torch.equal(tiled, torch.cat([separate[:, v] for v in range(2)], dim=-1))


@pytest.mark.parametrize("position", ["right", "left"])
def test_missing_view_slots_are_black(position):
    views = _views()
    tiled = apply_layout(views, "tiled", pad_views_to=3, pad_position=position)
    assert tiled.shape == (3, 2, 4, 15)
    black = tiled[..., 10:] if position == "right" else tiled[..., :5]
    real = tiled[..., :10] if position == "right" else tiled[..., 5:]
    assert torch.count_nonzero(black) == 0
    assert torch.equal(real, torch.cat(views, dim=-1))
    assert len(pad_views(views, pad_views_to=1)) == 2


def test_single_view_separate_layout_drops_the_view_axis():
    (view,) = _views(n=1)
    assert torch.equal(apply_layout([view], "separate"), view)
    assert apply_layout([view], "separate", squeeze_single=False).shape == (3, 1, 2, 4, 5)


def test_layout_rejects_bad_input():
    views = _views()
    with pytest.raises(ValueError):
        apply_layout(views, "stacked")
    with pytest.raises(ValueError):
        apply_layout([views[0], views[1][:, :, :2]], "tiled")
    with pytest.raises(ValueError):
        apply_layout([], "tiled")
    with pytest.raises(ValueError):
        pad_views(views, pad_views_to=3, pad_position="top")


def test_canvas_padding():
    frame = torch.ones(3, 2, 4, 10)
    assert pad_to_width(frame, None) is frame
    assert pad_to_width(frame, 8) is frame
    right = pad_to_width(frame, 13)
    assert right.shape[-1] == 13
    assert torch.equal(right[..., :10], frame) and torch.count_nonzero(right[..., 10:]) == 0
    center = pad_to_width(frame, 13, pad_position="center")
    assert torch.count_nonzero(center[..., :1]) == 0
    assert torch.equal(center[..., 1:11], frame)
    assert torch.count_nonzero(center[..., 11:]) == 0


# ---------------------------------------------------------------------------
# action targets
# ---------------------------------------------------------------------------
class _Loader:
    def __init__(self, arrays, zarr=None):
        self.arrays = arrays
        self.zarr = zarr

    def load_trajectory(self, episode, key, row_indices=None):
        return self.arrays[key]

    def load_pusht_zarr(self):
        return self.zarr


def _rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _expected_twist(p0, p1, yaw0, yaw1):
    # T1 @ inv(T0) for poses that rotate about z only.
    d_rot = _rz(yaw1) @ _rz(yaw0).T
    return np.concatenate([p1 - d_rot @ p0, [0.0, 0.0, yaw1 - yaw0]])


def _cfg(**overrides):
    return DatasetConfig(layout="separate", n_frames=4, height=8, per_view_w=8, **overrides)


T = 8
POS = np.stack([0.01 * np.arange(T), 0.02 * np.arange(T), -0.01 * np.arange(T)], axis=1) + 0.3
YAW = 0.05 * np.arange(T)
QUAT = np.stack([np.zeros(T), np.zeros(T), np.sin(YAW / 2), np.cos(YAW / 2)], axis=1)  # xyzw
GRIP = np.stack([0.04 - 0.002 * np.arange(T), -(0.04 - 0.002 * np.arange(T))], axis=1)


def test_se3_quat_action_is_the_scaled_pose_delta():
    loader = _Loader({
        "low_dim/robot0_eef_pos": POS,
        "low_dim/robot0_eef_quat": QUAT,
        "low_dim/robot0_gripper_qpos": GRIP,
    })
    cfg = _cfg(se3_scale=50.0, gripper_scale=80.0)
    du = actions.SE3QuatDeltaAction().compute(loader, None, [0, 1, 2, 5], cfg)
    expected = np.stack([
        np.concatenate([50.0 * _expected_twist(POS[t], POS[t + 1], YAW[t], YAW[t + 1]),
                        [80.0 * (GRIP[t + 1, 0] - GRIP[t, 0])]])
        for t in (0, 1, 2, 5)
    ])
    assert du.shape == (4, 7)
    np.testing.assert_allclose(du, expected, rtol=0, atol=1e-10)
    with pytest.raises(RuntimeError, match="out of bounds"):
        actions.SE3QuatDeltaAction().compute(loader, None, [T - 1], cfg)


def test_droid_se3_action_uses_euler_poses():
    cart = np.concatenate([POS, np.zeros((T, 2)), YAW[:, None]], axis=1)
    grip = 0.1 * np.arange(T)
    loader = _Loader({
        "observation/robot_state/cartesian_position": cart,
        "observation/robot_state/gripper_position": grip,
    })
    cfg = _cfg(action_mode="droid_se3", se3_scale=2.0, gripper_scale=3.0)
    du = actions.DroidSE3DeltaAction().compute(loader, None, [0, 3], cfg)
    expected = np.stack([
        np.concatenate([2.0 * _expected_twist(POS[t], POS[t + 1], YAW[t], YAW[t + 1]), [3.0 * 0.1]])
        for t in (0, 3)
    ])
    np.testing.assert_allclose(du, expected, rtol=0, atol=1e-10)


def test_transition_pairs():
    ts, ts1 = actions._resolve_fixed_transition_pairs([0, 2], horizon=6, linearize=2)
    assert ts.tolist() == [0, 2] and ts1.tolist() == [2, 4]
    with pytest.raises(ValueError):
        actions._resolve_fixed_transition_pairs([-1], horizon=6, linearize=1)
    with pytest.raises(RuntimeError):
        actions._resolve_fixed_transition_pairs([5], horizon=6, linearize=1)

    stamps = np.array([0, 100, 210, 300, 420, 500])
    _, ts1 = actions._resolve_time_aware_transition_pairs([0, 1, 2, 3], 6, 1, stamps, None)
    assert ts1.tolist() == [1, 2, 4, 4]  # target delta = median step (100 ns)
    _, ts1 = actions._resolve_time_aware_transition_pairs([0, 1, 2, 3], 6, 1, stamps, 2e-7)
    assert ts1.tolist() == [2, 3, 4, 5]
    with pytest.raises(RuntimeError):
        actions._resolve_time_aware_transition_pairs([4], 6, 1, stamps, 2e-7)


def test_qpos_delta_action_selects_joints():
    qpos = np.stack([np.arange(T) ** 2, 2.0 * np.arange(T), 0.5 * np.arange(T), -np.arange(T)], axis=1)
    loader = _Loader({"qpos": qpos})
    du = actions.QposDeltaAction().compute(loader, None, [0, 1, 4], _cfg(qpos_indices=[0, 2], action_scale=2.0))
    np.testing.assert_allclose(du, [[2.0, 1.0], [6.0, 1.0], [18.0, 1.0]])
    du_all = actions.QposDeltaAction().compute(loader, None, [1], _cfg())
    np.testing.assert_allclose(du_all, [[3.0, 2.0, 0.5, -1.0]])
    with pytest.raises(RuntimeError, match="out of bounds"):
        actions.QposDeltaAction().compute(loader, None, [T - 1], _cfg())


def test_pusht_action_is_the_clipped_command_delta():
    rng = np.random.default_rng(0)
    action = rng.uniform(0, 100, size=(10, 2))
    state = rng.uniform(0, 100, size=(10, 3))
    zarr = SimpleNamespace(
        episode_ends=np.array([5, 10]), action=action, state=state,
        action_abs_max=np.array([20.0, 40.0]), q_min=np.array([0.0, 10.0]), q_max=np.array([100.0, 90.0]),
    )
    cfg = _cfg(action_mode="pusht_pos_cmd", qpos_indices=[0, 1], action_scale=0.5)
    episode = SimpleNamespace(episode_id="1")  # rows 5..9
    du = actions.PushTPosCmdDeltaAction().compute(_Loader({}, zarr), episode, [0, 1, 3], cfg)

    def norm(q):
        return 2 * (q - zarr.q_min) / (zarr.q_max - zarr.q_min + 1e-8) - 1.0

    first = norm(state[6, :2]) - norm(state[5, :2])
    later = [np.clip((action[5 + t] - action[4 + t]) / (zarr.action_abs_max + 1e-8), -1, 1) for t in (1, 3)]
    np.testing.assert_allclose(du, 0.5 * np.stack([first, *later]), rtol=0, atol=1e-12)
    with pytest.raises(NotImplementedError):
        actions.PushTPosCmdDeltaAction().compute(object(), episode, [0], cfg)


def test_action_model_selection():
    assert type(actions.resolve_action_model(_cfg())) is actions.SE3QuatDeltaAction
    assert type(actions.resolve_action_model(_cfg(action_mode="qpos_delta"))) is actions.QposDeltaAction
    with pytest.raises(ValueError, match="Unknown action_mode"):
        actions.resolve_action_model(_cfg(action_mode="joint"))


def test_mixture_counts_the_samples_it_skips(monkeypatch, capsys):
    from vera.datasets import mixture, registry

    class _Subset:
        def __init__(self, fail):
            self.fail = fail

        def __len__(self):
            return 4

        def __getitem__(self, idx):
            if self.fail:
                raise RuntimeError("unreadable clip")
            return {"idx": idx}

    monkeypatch.setattr(registry, "build_dataset", lambda cfg, stage: _Subset(cfg["fail"]))
    cfg = {
        "subset/good": {"fail": False},
        "subset/bad": {"fail": True},
        "training": {"weight_type": "absolute", "weight": {"good": 1.0, "bad": 1.0}},
        "skip_log_every": 10,
    }
    ds = mixture.MixtureDataset(cfg, split="training")
    np.random.seed(0)
    it = iter(ds)
    samples = [next(it) for _ in range(20)]
    assert all(set(s) == {"idx"} for s in samples)
    assert ds.skipped["good"] == 0
    assert ds.skipped["bad"] == ds.drawn["bad"] > 0
    assert ds.drawn["good"] == 20
    out = capsys.readouterr().out
    assert "skipped/drawn samples per subset" in out

    previous = f"bad {ds.skipped['bad']}/{ds.drawn['bad']}"
    next(iter(ds))  # a new pass prints the totals of the previous one and starts again
    assert previous in capsys.readouterr().out
    assert sum(ds.drawn.values()) - ds.skipped["bad"] == 1
