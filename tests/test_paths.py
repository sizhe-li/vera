"""Packaged resources and optional checkouts resolve independently of the working directory."""

import json
import os
import sys

import pytest

from vera.utils import paths


@pytest.fixture
def settings(tmp_path, monkeypatch):
    path = tmp_path / "settings" / "paths.json"
    path.parent.mkdir()
    path.write_text("{}")
    monkeypatch.setenv("VERA_PATHS_CONFIG", str(path))
    monkeypatch.delenv("VERA_ALLTRACKER_ROOT", raising=False)
    return path


def test_package_configuration_is_independent_of_cwd(settings, tmp_path, monkeypatch):
    expected = paths.configuration_path("algorithm/wan_t2v.yaml")
    root = paths.repository_root()
    assert expected.is_file()
    monkeypatch.chdir(tmp_path)
    assert paths.configuration_path("algorithm/wan_t2v.yaml") == expected
    assert paths.repository_root() == root
    assert root / "vera" / "configurations" == paths.configuration_path()


@pytest.mark.parametrize("relative", ["../outside.yaml", "/outside.yaml"])
def test_configuration_path_cannot_escape_package(relative):
    with pytest.raises(ValueError, match="relative"):
        paths.configuration_path(relative)


def test_dependency_paths_are_relative_to_settings_file(settings, tmp_path, monkeypatch):
    settings.write_text(json.dumps({"dependencies": {"alltracker": "../alltracker"}}))
    monkeypatch.chdir(tmp_path.parent)
    assert paths.dependency_root("alltracker") == tmp_path / "alltracker"


def test_environment_overrides_settings_file(settings, tmp_path, monkeypatch):
    settings.write_text(json.dumps({"dependencies": {"alltracker": "/machine/alltracker"}}))
    monkeypatch.setenv("VERA_ALLTRACKER_ROOT", str(tmp_path / "selected-tracker"))
    assert paths.dependency_root("alltracker") == tmp_path / "selected-tracker"


def test_missing_explicit_settings_file_is_an_error(settings):
    settings.unlink()
    with pytest.raises(FileNotFoundError, match="VERA_PATHS_CONFIG"):
        paths.dependency_root("alltracker")


def test_optional_tracker_uses_explicit_checkout(settings, tmp_path, monkeypatch):
    from vera.tracking.alltracker_inference import _ensure_alltracker_path

    checkout = tmp_path / "tracker"
    checkout.mkdir()
    settings.write_text(json.dumps({"dependencies": {"alltracker": str(checkout)}}))
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert _ensure_alltracker_path() == checkout
    assert sys.path[0] == str(checkout)
    assert _ensure_alltracker_path() == checkout
    assert sys.path.count(str(checkout)) == 1


def test_optional_tracker_without_override_does_not_guess_checkout(settings, tmp_path, monkeypatch):
    from vera.tracking.alltracker_inference import _ensure_alltracker_path

    (tmp_path / "third_party" / "alltracker").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    before = list(sys.path)
    assert _ensure_alltracker_path() is None
    assert sys.path == before


def test_wan_fallback_uses_packaged_config(settings, tmp_path, monkeypatch):
    from vera.policy.motion_policy_loading import _default_wan_config_path

    shadow = tmp_path / "configurations" / "algorithm"
    shadow.mkdir(parents=True)
    (shadow / "wan_t2v.yaml").write_text("wrong: config")
    monkeypatch.chdir(tmp_path)
    assert _default_wan_config_path() == paths.configuration_path("algorithm/wan_t2v.yaml")


def test_packaged_colormap_loads():
    import numpy as np
    from vera.tracking.visualization import ColorMap2d

    colors = ColorMap2d()(np.array([[0.0, 0.0], [1.0, 1.0]]))
    assert colors.shape == (2, 3)
    assert colors.dtype == np.uint8


@pytest.fixture
def no_settings(monkeypatch):
    for name in ("VERA_TORCH_SHARING_STRATEGY", "OKTO_TORCH_SHARING_STRATEGY"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_getenv_reads_the_vera_name(no_settings):
    no_settings.setenv("VERA_TORCH_SHARING_STRATEGY", "file_system")
    assert paths.getenv("VERA_TORCH_SHARING_STRATEGY") == "file_system"


def test_getenv_reads_the_previous_name(no_settings):
    no_settings.setenv(paths.PREVIOUS_ENV_PREFIX + "TORCH_SHARING_STRATEGY", "file_system")
    assert paths.getenv("VERA_TORCH_SHARING_STRATEGY") == "file_system"


def test_getenv_prefers_the_vera_name(no_settings):
    no_settings.setenv("VERA_TORCH_SHARING_STRATEGY", "")
    no_settings.setenv(paths.PREVIOUS_ENV_PREFIX + "TORCH_SHARING_STRATEGY", "file_system")
    assert paths.getenv("VERA_TORCH_SHARING_STRATEGY") == ""


def test_getenv_default(no_settings):
    assert paths.getenv("VERA_TORCH_SHARING_STRATEGY") is None
    assert paths.getenv("VERA_TORCH_SHARING_STRATEGY", "default") == "default"


@pytest.mark.parametrize("prefix", ["VERA_", paths.PREVIOUS_ENV_PREFIX])
def test_forced_wandb_tmpdir_honours_both_names(prefix, tmp_path, monkeypatch):
    import vera.main

    for name in ("WANDB_DIR", "WANDB_DATA_DIR", "WANDB_CACHE_DIR", "TMPDIR", "TEMP", "TMP", "USER"):
        monkeypatch.delenv(name, raising=False)
    for other in ("VERA_", paths.PREVIOUS_ENV_PREFIX):
        monkeypatch.delenv(other + "FORCE_TMPDIR_FOR_WANDB", raising=False)
    monkeypatch.setenv(prefix + "FORCE_TMPDIR_FOR_WANDB", "1")
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    monkeypatch.setattr(vera.main.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    vera.main._ensure_writable_wandb_dirs(tmp_path / "out")
    assert os.environ["TMPDIR"] == str(tmp_path / "tmp" / "user" / "vera_tmp_7")


def test_checkpoint_cache_folder():
    from vera.utils import ckpt_utils

    assert ckpt_utils._USER_CKPT_CACHE_DIR.parts[-2:] == ("vera", "checkpoints")
