"""W&B checkpoint downloads land in the repository and fall back to the user cache."""
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import vera
import vera.main
from vera.utils import ckpt_utils

RUN_PATH = "entity/project/abcd1234"


class _Artifact:
    type = "model"
    state = "COMMITTED"
    name = "model-abcd1234"

    def __init__(self, version="v0", aliases=("latest",)):
        self.version = version
        self.aliases = list(aliases)

    def download(self, root):
        Path(root).mkdir(parents=True, exist_ok=True)
        (Path(root) / "model.ckpt").write_bytes(b"ckpt")


class _Run:
    config = {}

    def __init__(self, artifacts):
        self._artifacts = artifacts

    def logged_artifacts(self):
        return list(self._artifacts)


@pytest.fixture
def wandb_run(monkeypatch):
    artifacts = []

    class _Api:
        def run(self, run_path):
            assert run_path == RUN_PATH
            return _Run(artifacts)

    monkeypatch.setattr(ckpt_utils.wandb, "Api", _Api)
    return artifacts


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    cache = tmp_path / "cache" / "checkpoints"
    monkeypatch.setattr(ckpt_utils, "_USER_CKPT_CACHE_DIR", cache)
    return cache


def _cfg(load):
    return OmegaConf.create({"load": load, "wandb": {"entity": "entity", "project": "project"}})


def test_downloads_land_inside_the_repository():
    repo = Path(vera.__file__).resolve().parents[1]
    assert ckpt_utils._DOWNLOADED_ROOT == repo / "outputs" / "downloaded"


def test_download_into_the_requested_folder(wandb_run, cache_dir, tmp_path):
    wandb_run.append(_Artifact())
    path = ckpt_utils.download_checkpoint(RUN_PATH, tmp_path / "downloaded")
    assert path == tmp_path / "downloaded" / RUN_PATH / "model.ckpt"
    assert path.read_bytes() == b"ckpt"


def test_a_run_without_a_model_artifact_raises(wandb_run, cache_dir, tmp_path):
    with pytest.raises(FileNotFoundError, match="no committed model checkpoint"):
        ckpt_utils.download_checkpoint(RUN_PATH, tmp_path / "downloaded")


def test_unwritable_folder_falls_back_to_the_cache_and_run_local_loads_it(
    wandb_run, cache_dir, tmp_path, monkeypatch
):
    wandb_run.append(_Artifact())
    blocked = tmp_path / "file"
    blocked.write_text("")
    path = ckpt_utils.download_checkpoint(RUN_PATH, blocked / "downloaded")
    assert path == cache_dir / RUN_PATH / "model.ckpt"
    assert path.is_file()

    assert vera.main._checkpoint_path(_cfg("abcd1234"), None, path) == path
    monkeypatch.setattr(ckpt_utils, "_DOWNLOADED_ROOT", blocked / "downloaded")
    assert vera.main._checkpoint_path(_cfg("abcd1234"), None) == path
    assert vera.main._checkpoint_path(_cfg(None), "abcd1234") == path


def test_a_local_load_path_is_used_as_given():
    assert vera.main._checkpoint_path(_cfg("ckpts/model.ckpt"), None) == "ckpts/model.ckpt"
