"""The WAN I2V recipe reads its fine-tune checkpoint from VERA_WAN_TUNED_CKPT and stops when it is unset."""
import pytest


def _compose_wan_recipe(*overrides):
    from hydra import compose, initialize_config_module

    with initialize_config_module(config_module="vera.configurations", version_base=None):
        return compose(config_name="config_wan_combined_4env", overrides=list(overrides))


def test_the_tuned_checkpoint_comes_from_the_environment(monkeypatch):
    model = _compose_wan_recipe().algorithm.model
    monkeypatch.delenv("VERA_WAN_TUNED_CKPT", raising=False)
    assert model.tuned_ckpt_path is None
    assert model.require_tuned_ckpt is True
    monkeypatch.setenv("VERA_WAN_TUNED_CKPT", "/ckpts/video_model.ckpt")
    assert model.tuned_ckpt_path == "/ckpts/video_model.ckpt"


def test_training_without_the_tuned_checkpoint_stops(monkeypatch):
    from vera.training.tasks.wan.wan_i2v import WanImageToVideo

    monkeypatch.delenv("VERA_WAN_TUNED_CKPT", raising=False)
    with pytest.raises(ValueError, match="VERA_WAN_TUNED_CKPT"):
        WanImageToVideo(_compose_wan_recipe().algorithm)


@pytest.mark.parametrize(
    "env, overrides",
    [("/ckpts/video_model.ckpt", []), (None, ["algorithm.model.require_tuned_ckpt=false"])],
)
def test_training_starts_with_a_checkpoint_or_from_the_base_weights(monkeypatch, env, overrides):
    from vera.training.tasks.wan.wan_i2v import WanImageToVideo

    if env is None:
        monkeypatch.delenv("VERA_WAN_TUNED_CKPT", raising=False)
    else:
        monkeypatch.setenv("VERA_WAN_TUNED_CKPT", env)
    algo = WanImageToVideo(_compose_wan_recipe(*overrides).algorithm)
    assert algo.cfg.model.tuned_ckpt_path == env
