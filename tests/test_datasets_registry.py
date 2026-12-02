"""build_dataset builds every registered dataset name, from small synthetic CSV, mp4 and packed files."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from vera.datasets import registry
from vera.datasets.core import packed
from vera.datasets.idm_dataset import IDMDataset
from vera.datasets.registry import build_dataset
from vera.datasets.video_dataset import VideoModelDataset
from tests.test_datasets_packed import _idm_cfg, _write_pack

H, W, N_FRAMES = 16, 32, 16


def _view_value(v):
    return 40 + 60 * v


def _write_mp4(path, v):
    cv2 = pytest.importorskip("cv2")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for _ in range(N_FRAMES):
        writer.write(np.full((H, W, 3), _view_value(v), dtype=np.uint8))
    writer.release()
    assert path.stat().st_size > 0


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _droid(root, name):
    views = ["ext1", "ext2", "wrist"]
    rows = []
    for i, success in enumerate([True, False, True]):
        folder = "success" if success else "failure"
        paths = {v: f"{folder}/traj_{i}/{v}.mp4" for v in views}
        for k, v in enumerate(views):
            _write_mp4(root / paths[v], k)
        rows.append({
            "trajectory_id": f"traj_{i}", "video_path": paths["ext1"],
            **{f"view_{v}_video_path": paths[v] for v in views},
            "fps": 30, "n_frames": N_FRAMES, "height": H, "width": W, "success": success,
            "gemini_caption": f"task {i}", "task_class": "droid",
        })
    _write_csv(root / "metadata_droid_test.csv", rows)
    cfg = {"metadata_path": "metadata_droid_test.csv", "fps": 10, "width": 3 * W, "concat_views": views}
    return cfg, views, ["traj_0", "traj_2"]


def _long(root, name, *, csv_name, views, explicit_csv):
    rows = []
    for i in range(2):
        for k, v in enumerate(views):
            rel = f"traj_{i}/{v}.mp4"
            _write_mp4(root / rel, k)
            rows.append({"trajectory_id": f"traj_{i}", "view": v, "video_path": rel, "n_frames": N_FRAMES,
                         "fps": 10, "height": H, "width": W, "caption": f"task {i}"})
    csv_path = (root.parent / f"{name}_meta" / csv_name) if explicit_csv else (root / csv_name)
    _write_csv(csv_path, rows)
    cfg = {"fps": 10, "width": len(views) * W, "concat_views": views}
    if explicit_csv:
        cfg["metadata_path"] = str(csv_path)
    return cfg, views, ["traj_0", "traj_1"]


def _mimicgen_dualview(root, name):
    views = ["agentview_image_rgb", "robot0_eye_in_hand_image_rgb"]
    rows = []
    for i in range(2):
        for k, v in enumerate(views):
            _write_mp4(root / f"core/demo_{i}/{v}.mp4", k)
        rows.append({"trajectory_id": f"demo_{i}", "view": views[0], "video_path": f"core/demo_{i}/{views[0]}.mp4",
                     "n_frames": N_FRAMES, "fps": 10, "height": H, "width": W, "caption": f"task {i}"})
    _write_csv(root / "mimicgen_test_metadata.csv", rows)
    return {"fps": 10, "width": 2 * W, "concat_views": views}, views, ["demo_0", "demo_1"]


VIDEO_CASES = {
    "droid": _droid,
    "droid_flow": _droid,
    "allegro_sim": lambda root, name: _long(
        root, name, csv_name="allegro_apptainer_test.csv", views=["camera_0_rgb", "camera_1_rgb", "camera_2_rgb"],
        explicit_csv=True,
    ),
    "allegro_real": lambda root, name: _long(
        root, name, csv_name="allegro_real_test.csv", views=["cam_a_rgb", "cam_b_rgb"], explicit_csv=False,
    ),
    "mimicgen": _mimicgen_dualview,
}


@pytest.mark.parametrize("name", sorted(VIDEO_CASES))
def test_video_source_builds_and_tiles_its_views(tmp_path, name):
    pytest.importorskip("decord")
    root = tmp_path / "data"
    extra, views, episode_ids = VIDEO_CASES[name](root, name)
    cfg = {"name": name, "layout": "tiled", "data_root": str(root), "height": H, "n_frames": 4, **extra}
    ds = build_dataset(cfg, stage="training")
    assert type(ds) is VideoModelDataset
    assert type(ds.source) is registry._SOURCES[name][0]
    assert [ep.episode_id for ep in ds.source.list_episodes()] == episode_ids
    assert len(ds) == len(episode_ids)

    sample = ds[1]
    assert sample["prompts"] == ("task 2" if name.startswith("droid") else "task 1")
    assert sample["videos"].shape == (4, 3, H, len(views) * W)
    rgb = sample["videos"].add(1.0).div(2.0)
    for k in range(len(views)):
        slot = rgb[:, :, :, k * W:(k + 1) * W]
        assert abs(float(slot.mean()) * 255 - _view_value(k)) < 4, (name, k)
    stride = 3 if name.startswith("droid") else 1  # 30 fps DROID videos, 10 fps for the others
    span = int(sample["video_frame_indices"][-1] - sample["video_frame_indices"][0])
    assert span == 4 * stride - 1
    assert not {"rgb", "frame_indices", "episode_id"} & set(sample)


COMBINED_4ENV = Path(registry.__file__).parents[1] / "configurations" / "dataset" / "combined_4env.yaml"


@pytest.mark.parametrize(
    "name, csv_name, earlier_csv",
    [
        ("allegro_sim", "allegro_apptainer_directional.csv", "allegro_apptainer_a.csv"),
        ("mimicgen", "mimicgen_all_dualview_metadata.csv", "mimicgen_a.csv"),
        ("droid_flow", "metadata_droid_raw_mv_cleaned_captioned.csv", "metadata_droid_raw_mv.csv"),
    ],
)
def test_combined_4env_subsets_read_their_named_csv(tmp_path, name, csv_name, earlier_csv):
    subset = OmegaConf.load(COMBINED_4ENV)[f"subset/{name}"]
    assert subset.metadata_path == csv_name
    for f in (earlier_csv, csv_name):
        (tmp_path / f).write_text("trajectory_id\n")
    assert sorted(p.name for p in tmp_path.glob("*.csv"))[0] == earlier_csv
    source = registry._make_source(
        registry._SOURCES[name][0], tmp_path, name=name,
        metadata_path=subset.metadata_path, concat_views=None,
    )
    assert source._resolve_csv() == tmp_path / csv_name


@pytest.fixture
def pack_root(tmp_path):
    _write_pack(tmp_path)
    yield tmp_path
    packed.clear_packed_caches()


@pytest.mark.parametrize("name", sorted(registry._PACKED_NAMES))
def test_packed_name_builds_the_idm_dataset(pack_root, name):
    ds = build_dataset(_idm_cfg(pack_root, name), stage="validation")
    assert type(ds) is IDMDataset
    assert type(ds.source).__name__ == "PackedSource" and ds.source.name == name
    assert len(ds) == 3


def test_every_registered_name_is_covered():
    assert set(VIDEO_CASES) | {"pusht"} == set(registry._SOURCES)


def test_source_constructor_errors_are_not_retried(tmp_path, monkeypatch):
    calls = []

    class BrokenSource(registry.LongFormatVideoSource):
        name = "broken"

        def __init__(self, *args, **kwargs):
            calls.append(kwargs)
            raise TypeError("bad metadata")

    monkeypatch.setitem(registry._SOURCES, "broken", (BrokenSource, registry.DroidViewLoader))
    cfg = {"name": "broken", "layout": "tiled", "data_root": str(tmp_path), "metadata_path": "m.csv",
           "concat_views": ["a"]}
    with pytest.raises(TypeError, match="bad metadata"):
        build_dataset(cfg, stage="training")
    assert calls == [{"metadata_path": "m.csv", "concat_views": ["a"]}]
