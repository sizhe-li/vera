"""Command-line shortcuts (``@name``) and backbone overrides expand to Hydra overrides."""
from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from vera.utils.hydra_utils import unwrap_shortcuts

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "vera" / "configurations"


def _unwrap(argv, config_path=CONFIG_DIR, config_name="config"):
    return unwrap_shortcuts(list(argv), config_path=str(config_path), config_name=config_name)


def test_shortcut_expands_to_overrides():
    argv = _unwrap(["main.py", "@DPT/M", "experiment.training.max_steps=2"])
    assert argv == [
        "main.py",
        "++algorithm={model: {image_size: ${dataset.resolution}, backbone_preset: small, neck_preset: M}}",
        "experiment.training.max_steps=2",
    ]


def test_shortcut_overrides_compose_with_a_recipe():
    from hydra import compose, initialize_config_module

    overrides = _unwrap(["main.py", "@DPT/L"])[1:]
    with initialize_config_module(config_module="vera.configurations", version_base=None):
        cfg = compose(config_name="config_pusht_dpt_jacobian", overrides=overrides)
    assert cfg.algorithm.model.backbone_preset == "base"
    assert cfg.algorithm.model.neck_preset == "L"
    assert cfg.algorithm.model.image_size == cfg.dataset.resolution
    assert cfg.algorithm.supervision == "flow"


def test_unknown_shortcut_raises():
    with pytest.raises(ValueError, match="@nope not found"):
        _unwrap(["main.py", "@nope"])


def _backbone_overrides(name):
    values = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / "algorithm" / "backbone" / f"{name}.yaml"))
    return ["algorithm.backbone=null"] + [f"++algorithm.backbone.{key}=" for key in values]


def _check_backbone(argv, name):
    assert argv[0] == "main.py"
    expected = _backbone_overrides(name)
    assert argv[1] == expected[0]
    assert [arg.split("=")[0] + "=" for arg in argv[2:]] == expected[1:]
    assert "++algorithm.backbone.name=u_net3d" in argv


def test_backbone_override_from_the_package_folder(monkeypatch):
    monkeypatch.chdir(CONFIG_DIR.parent)
    _check_backbone(_unwrap(["main.py", "algorithm/backbone=u_net3d_small"]), "u_net3d_small")


def test_backbone_override_from_the_repository_root(monkeypatch):
    monkeypatch.chdir(ROOT)
    _check_backbone(_unwrap(["main.py", "algorithm/backbone=u_net3d_small"]), "u_net3d_small")


@pytest.fixture
def shortcut_dir(tmp_path):
    (tmp_path / "config.yaml").write_text("defaults:\n  - dataset: first\n  - _self_\n")
    (tmp_path / "config_second.yaml").write_text("defaults:\n  - config\n  - override /dataset: second\n  - _self_\n")
    shortcut = tmp_path / "shortcut" / "tune"
    shortcut.mkdir(parents=True)
    (shortcut / "base.yaml").write_text("lr: 0.1\n")
    (shortcut / "first.yaml").write_text("steps: 1\n")
    (shortcut / "second.yaml").write_text("steps: 2\n")
    return tmp_path


def test_per_dataset_shortcut_follows_the_default_dataset(shortcut_dir):
    assert _unwrap(["main.py", "@tune"], config_path=shortcut_dir) == ["main.py", "++lr=0.1", "++steps=1"]


def test_per_dataset_shortcut_follows_a_dataset_override(shortcut_dir):
    argv = _unwrap(["main.py", "dataset=second", "@tune"], config_path=shortcut_dir)
    assert argv == ["main.py", "dataset=second", "++lr=0.1", "++steps=2"]


def test_per_dataset_shortcut_follows_the_named_recipe(shortcut_dir):
    argv = _unwrap(["main.py", "--config-name=config_second", "@tune"], config_path=shortcut_dir)
    assert argv == ["main.py", "--config-name=config_second", "++lr=0.1", "++steps=2"]


@pytest.mark.parametrize("recipe", sorted(path.stem for path in CONFIG_DIR.glob("config*.yaml")))
def test_shortcuts_use_the_dataset_hydra_composes(recipe):
    from hydra import compose, initialize_config_module

    from vera.utils.hydra_utils import _default_dataset

    with initialize_config_module(config_module="vera.configurations", version_base=None):
        cfg = compose(config_name=recipe, return_hydra_config=True)
    assert _default_dataset(str(CONFIG_DIR), recipe) == cfg.hydra.runtime.choices.dataset


@pytest.mark.parametrize("flag", [["--config-name=config_pusht_dpt_jacobian"], ["-cn", "config_pusht_dpt_jacobian"]])
def test_a_recipe_with_a_backbone_override_from_the_repository_root(flag, monkeypatch, tmp_path):
    shortcut = tmp_path / "shortcut" / "tune"
    shortcut.mkdir(parents=True)
    (shortcut / "base.yaml").write_text("lr: 0.1\n")
    (shortcut / "pusht_noise_packed.yaml").write_text("steps: 2\n")
    for path in CONFIG_DIR.glob("config*.yaml"):
        (tmp_path / path.name).write_text(path.read_text())
    (tmp_path / "algorithm").symlink_to(CONFIG_DIR / "algorithm")
    monkeypatch.chdir(ROOT)
    argv = _unwrap(["main.py", *flag, "@tune", "algorithm/backbone=u_net3d_small"], config_path=tmp_path)
    assert argv[: len(flag) + 3] == ["main.py", *flag, "++lr=0.1", "++steps=2"]
    _check_backbone([argv[0], *argv[len(flag) + 3 :]], "u_net3d_small")
