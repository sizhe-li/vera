"""Packed-episode reading and the datasets built on it, on a small synthetic pack."""
from __future__ import annotations

import io
import json
import multiprocessing

import numpy as np
import pytest
import torch
from PIL import Image

from vera.datasets.core import packed
from vera.datasets.core.flow_codec import decode_flow_payload, encode_flow_payload
from vera.datasets.registry import build_dataset

T, H, W = 8, 8, 12
VIEWS = ["agentview_image", "robot0_eye_in_hand_image"]
N_EPISODES = 3


def _pixels(ep, v, t):
    base = 20 * t + 7 * v + 3 * ep + 1
    img = base + np.arange(W)[None, :, None] + 30 * np.arange(3)[None, None, :]
    return np.broadcast_to(img, (H, W, 3)).astype(np.uint8)


def _flow(v, t):
    flow = np.empty((2, H, W), dtype=np.float32)
    flow[0] = t + 1 + 0.25 * v
    flow[1] = -(t + 1)
    return flow


def _trajectories(ep):
    t = np.arange(T, dtype=np.float64)
    pos = np.stack([0.01 * t + 0.1 * ep, 0.02 * t, -0.01 * t], axis=1)
    yaw = 0.05 * t
    quat = np.stack([0 * t, 0 * t, np.sin(yaw / 2), np.cos(yaw / 2)], axis=1)
    grip = np.stack([0.04 - 0.002 * t, -(0.04 - 0.002 * t)], axis=1)
    qpos = np.stack([t ** 2, 2 * t, 0.5 * t, -t], axis=1) + ep
    cart = np.concatenate([pos, np.zeros((T, 2)), yaw[:, None]], axis=1)
    return {
        "low_dim/robot0_eef_pos": pos,
        "low_dim/robot0_eef_quat": quat,
        "low_dim/robot0_gripper_qpos": grip,
        "qpos": qpos,
        "observation/robot_state/cartesian_position": cart,
        "observation/robot_state/gripper_position": 0.1 * t,
    }


def _png(pixels):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return np.frombuffer(buf.getvalue(), dtype=np.uint8)


def _write_pack(root):
    rels = []
    for ep in range(N_EPISODES):
        arrays = {}
        for key, values in _trajectories(ep).items():
            arrays["traj_" + key.replace("/", "__")] = values
        for v, view in enumerate(VIEWS):
            for t in range(T):
                arrays[f"frame_{t:06d}_view_{view}"] = _png(_pixels(ep, v, t))
                if t < T - 1:
                    payload = encode_flow_payload(_flow(v, t), codec="raw_npy")
                    arrays[f"flow_{t:06d}_view_{view}"] = np.frombuffer(payload, dtype=np.uint8)
        metadata = {
            "episode_id": f"ep_{ep:03d}",
            "num_frames": T,
            "views": VIEWS,
            "rgb_entries": {view: {"num_frames": T} for view in VIEWS},
            "flow_entries": {view: {"codec": "raw_npy", "num_frames": T - 1} for view in VIEWS},
            "trajectory_entries": {key: {"shape": list(np.shape(x))} for key, x in _trajectories(ep).items()},
        }
        arrays[packed.PACKED_METADATA_KEY] = np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8)
        rel = f"shard_000/ep_{ep:03d}.npz"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        np.savez(root / rel, **arrays)
        rels.append(rel)
    (root / "index.json").write_text(json.dumps({"episodes": [{"path": rel} for rel in rels]}))
    return [root / rel for rel in rels]


@pytest.fixture
def pack(tmp_path):
    paths = _write_pack(tmp_path)
    yield tmp_path, paths
    packed.clear_packed_caches()


# ---------------------------------------------------------------------------
# packed decode
# ---------------------------------------------------------------------------
def test_metadata_and_frames_decode(pack):
    _, paths = pack
    meta = packed.load_packed_metadata(paths[1])
    assert meta["episode_id"] == "ep_001" and meta["num_frames"] == T
    npz = packed.open_packed_npz(paths[1])
    assert packed.open_packed_npz(str(paths[1])) is npz
    np.testing.assert_array_equal(packed.decode_packed_rgb_frame(npz, 5, VIEWS[1]), _pixels(1, 1, 5))
    np.testing.assert_array_equal(packed.decode_packed_flow_frame(npz, 2, VIEWS[0], "raw_npy"), _flow(0, 2))


def test_missing_entries_raise(pack, tmp_path):
    _, paths = pack
    with pytest.raises(KeyError, match="traj_missing"):
        packed.load_packed_array(paths[0], "missing")
    bare = tmp_path / "bare.npz"
    np.savez(bare, x=np.zeros(1))
    with pytest.raises(KeyError, match="metadata"):
        packed.load_packed_metadata(bare)


@pytest.mark.parametrize("codec", ["raw_npy", "zlib_npy", "zstd_npy"])
def test_lossless_flow_codecs_round_trip(codec):
    flow = _flow(1, 3) * np.linspace(-1, 1, W, dtype=np.float32)
    payload = encode_flow_payload(flow, codec=codec)
    np.testing.assert_array_equal(decode_flow_payload(payload, codec=codec), flow)


def test_quantized_flow_codec_is_within_half_a_step():
    flow = np.random.default_rng(0).normal(scale=5.0, size=(2, H, W)).astype(np.float32)
    decoded = decode_flow_payload(encode_flow_payload(flow, codec="qint8_zstd_npz"), codec="qint8_zstd_npz")
    step = np.abs(flow).max() / 127.0
    assert decoded.dtype == np.float32 and decoded.shape == flow.shape
    assert np.abs(decoded - flow).max() <= step / 2 + 1e-6


@pytest.mark.parametrize("rows", [None, [2, 3, 4], [5, 1, 3], [0], []])
def test_trajectory_rows_in_range(pack, rows):
    _, paths = pack
    values = _trajectories(0)["low_dim/robot0_eef_pos"]
    got = packed.load_packed_array(paths[0], "low_dim/robot0_eef_pos", None if rows is None else np.asarray(rows))
    expected = values if rows is None else values[np.asarray(rows, dtype=np.int64)]
    assert got.shape == expected.shape
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    "rows",
    [
        [6, 7, 8],
        [-1],
        [0, 8],
    ],
)
def test_trajectory_rows_out_of_range_raise(pack, rows):
    _, paths = pack
    with pytest.raises(IndexError, match="out of bounds"):
        packed.load_packed_array(paths[0], "low_dim/robot0_eef_pos", np.asarray(rows))


def test_trajectory_cache_is_bounded_and_read_only(pack, monkeypatch):
    _, paths = pack
    first = packed.load_packed_array(paths[0], "qpos")
    assert packed.load_packed_array(paths[0], "qpos") is first
    assert not first.flags.writeable
    monkeypatch.setattr(packed, "_MAX_ARRAY_BYTES", first.nbytes)
    packed.load_packed_array(paths[0], "low_dim/robot0_eef_quat")
    assert packed._ARRAY_CACHE_BYTES <= first.nbytes
    assert len(packed._ARRAY_CACHE) == 1


def test_cache_follows_file_changes(pack):
    _, paths = pack
    before = packed.load_packed_array(paths[0], "qpos")
    archive = packed.open_packed_npz(paths[0])
    with np.load(paths[0]) as current:
        arrays = dict(current)
    arrays["traj_qpos"] = arrays["traj_qpos"] + 1.0
    np.savez(paths[1].parent / "replacement.npz", **arrays)
    (paths[1].parent / "replacement.npz").replace(paths[0])
    np.testing.assert_array_equal(packed.load_packed_array(paths[0], "qpos"), before + 1.0)
    assert packed.open_packed_npz(paths[0]) is not archive


def test_caches_reset_in_a_new_process(pack, monkeypatch):
    _, paths = pack
    archive = packed.open_packed_npz(paths[0])
    packed.load_packed_array(paths[0], "qpos")
    monkeypatch.setattr(packed, "_CACHE_PID", -1)
    reopened = packed.open_packed_npz(paths[0])
    assert reopened is not archive and archive.zip is None
    assert len(packed._ARRAY_CACHE) == 0


# ---------------------------------------------------------------------------
# forked workers
# ---------------------------------------------------------------------------
def _fork_context():
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("needs the fork start method")
    return multiprocessing.get_context("fork")


def _reopen_in_child(path, inherited, queue):
    queue.put(packed.open_packed_npz(path) is inherited)


def test_forked_process_opens_its_own_archive(pack):
    _, paths = pack
    inherited = packed.open_packed_npz(paths[0])
    ctx = _fork_context()
    queue = ctx.Queue()
    proc = ctx.Process(target=_reopen_in_child, args=(paths[0], inherited, queue))
    proc.start()
    reused = queue.get(timeout=60)
    proc.join(timeout=60)
    assert reused is False


class _PackReader(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = [str(p) for p in paths]

    def __len__(self):
        return 48

    def __getitem__(self, i):
        path = self.paths[i % len(self.paths)]
        npz = packed.open_packed_npz(path)
        t = (i // len(self.paths)) % T
        rgb = np.stack([packed.decode_packed_rgb_frame(npz, t, view) for view in VIEWS])
        pos = np.array(packed.load_packed_array(path, "low_dim/robot0_eef_pos"))
        return {"rgb": torch.from_numpy(rgb), "pos": torch.from_numpy(pos)}


def test_forked_dataloader_matches_single_process(pack):
    _, paths = pack
    ctx = _fork_context()
    dataset = _PackReader(paths)
    for p in paths:  # open every archive in the parent before the workers fork
        packed.open_packed_npz(p)
        packed.load_packed_array(p, "low_dim/robot0_eef_pos")
    reference = list(torch.utils.data.DataLoader(dataset, batch_size=4, num_workers=0))
    forked = list(torch.utils.data.DataLoader(dataset, batch_size=4, num_workers=2, multiprocessing_context=ctx))
    assert len(forked) == len(reference)
    for a, b in zip(reference, forked):
        assert torch.equal(a["rgb"], b["rgb"]) and torch.equal(a["pos"], b["pos"])


# ---------------------------------------------------------------------------
# datasets built through the registry
# ---------------------------------------------------------------------------
def _idm_cfg(root, name, **overrides):
    cfg = {
        "name": name,
        "data_root": str(root),
        "camera": {"views": list(VIEWS), "image_size": [H, W]},
        "sampling": {"num_frames": 4, "linearize_time_length": 1},
        "overfit_idx": 0,
        "oflow_scale": 0.5,
    }
    cfg.update(overrides)
    return cfg


def _rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _se3_du(ep, se3_scale=50.0, gripper_scale=80.0, gripper_key="low_dim/robot0_gripper_qpos"):
    traj = _trajectories(ep)
    pos = traj["low_dim/robot0_eef_pos"]
    yaw = 0.05 * np.arange(T)
    grip = np.asarray(traj[gripper_key]).reshape(T, -1)[:, 0]
    rows = []
    for t in range(4):
        d_rot = _rz(yaw[t + 1]) @ _rz(yaw[t]).T
        twist = np.concatenate([pos[t + 1] - d_rot @ pos[t], [0.0, 0.0, yaw[t + 1] - yaw[t]]])
        rows.append(np.concatenate([se3_scale * twist, [gripper_scale * (grip[t + 1] - grip[t])]]))
    return np.stack(rows)


def _expected_rgb(ep, frames):
    per_view = [np.stack([_pixels(ep, v, t) for t in frames]) for v in range(len(VIEWS))]
    rgb = torch.from_numpy(np.stack(per_view, axis=1)).permute(0, 1, 4, 2, 3)  # T, V, C, H, W
    return rgb.float() / 255.0


@pytest.mark.parametrize("name", ["robomimic", "mimicgen"])
def test_packed_idm_sample(pack, name):
    root, _ = pack
    ds = build_dataset(_idm_cfg(root, name), stage="validation")
    assert len(ds) == N_EPISODES
    sample = ds[0]
    assert set(sample) == {"rgb", "du", "flow"}
    assert sample["rgb"].shape == (4, 2, 3, H, W)
    torch.testing.assert_close(sample["rgb"], _expected_rgb(0, range(4)), rtol=0, atol=0)
    assert sample["du"].dtype == torch.float32
    np.testing.assert_allclose(sample["du"].numpy(), _se3_du(0), rtol=0, atol=1e-5)
    expected_flow = np.stack([np.stack([_flow(v, t) for v in range(2)]) for t in range(4)]) * 0.5
    np.testing.assert_allclose(sample["flow"].numpy(), expected_flow, rtol=0, atol=0)


def test_packed_idm_metadata_and_training_length(pack):
    root, _ = pack
    ds = build_dataset(_idm_cfg(root, "mimicgen"), stage="validation")
    meta = ds.get_metadata()
    assert meta["views"] == VIEWS and meta["oflow_scale"] == 0.5
    assert meta["action_normalization_mode"] == "none"
    train = build_dataset(_idm_cfg(root, "mimicgen", overfit_idx=None), stage="training")
    assert len(train) == 10_000_000
    sample = train[1]
    assert sample["du"].shape == (4, 7)


def test_packed_idm_minmax_normalization(pack):
    root, _ = pack
    lo, hi = [-1.0] * 7, [3.0] * 7
    ds = build_dataset(
        _idm_cfg(root, "mimicgen", action_normalization_mode="minmax", action_min=lo, action_max=hi),
        stage="validation",
    )
    expected = (_se3_du(0) + 1.0) / (4.0 + 1e-8) * 2.0 - 1.0
    np.testing.assert_allclose(ds[0]["du"].numpy(), expected, rtol=0, atol=1e-5)


def test_packed_allegro_qpos_delta(pack):
    root, _ = pack
    ds = build_dataset(_idm_cfg(root, "drake_allegro", qpos_indices=[0, 2]), stage="validation")
    du = ds[0]["du"].numpy()
    np.testing.assert_allclose(du, [[2 * t + 1, 0.5] for t in range(4)], rtol=0, atol=1e-6)


def test_packed_droid_se3_delta(pack):
    root, _ = pack
    ds = build_dataset(_idm_cfg(root, "droid", oflow_scale=1.0), stage="validation")
    expected = _se3_du(0, gripper_key="observation/robot_state/gripper_position")
    np.testing.assert_allclose(ds[0]["du"].numpy(), expected, rtol=0, atol=1e-5)


def test_packed_pusht_video_sample(pack):
    root, _ = pack
    cfg = {
        "name": "pusht",
        "layout": "tiled",
        "data_root": str(root),
        "height": H,
        "width": W,
        "n_frames": 4,
        "fps": 10,
        "concat_views": [VIEWS[0]],
    }
    ds = build_dataset(cfg, stage="training")
    assert len(ds) == N_EPISODES
    sample = ds[2]
    idx = sample["video_frame_indices"].numpy()
    assert (idx - idx[0]).tolist() == [0, 1, 2, 3] and 0 <= idx[0] <= T - 4
    expected = torch.from_numpy(np.stack([_pixels(2, 0, t) for t in idx])).permute(0, 3, 1, 2).float() / 255.0
    torch.testing.assert_close(sample["videos"], expected * 2 - 1, rtol=0, atol=0)
    assert sample["video_path"] == "ep_002"
    assert sample["prompts"] == ""
    assert sample["video_metadata"] == {"num_frames": 4, "height": H, "width": W}


def test_unknown_dataset_name_raises(pack):
    root, _ = pack
    with pytest.raises(NotImplementedError, match="no unified core"):
        build_dataset({"name": "nope", "data_root": str(root)}, stage="training")
