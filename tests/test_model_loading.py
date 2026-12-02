"""Checkpoint readers and inference models built without training imports."""

import os
import subprocess
import sys

import pytest
import torch
from omegaconf import OmegaConf

from vera.models.loading import (
    adapt_state_dict_prefixes,
    extract_wan_state_dict,
    load_checkpoint_weights_only,
    load_legacy_checkpoint,
)


@pytest.mark.parametrize("prefix", ["", "model.", "model.model.", "model._orig_mod.", "model.model._orig_mod.", "model._orig_mod.model._orig_mod."])
def test_wan_checkpoint_prefixes_select_dit_weights(prefix):
    tensor = torch.arange(4)
    state = {prefix + "patch_embedding.weight": tensor}
    if prefix:
        state["vae.weight"] = torch.zeros(2)
    result = extract_wan_state_dict({"state_dict": state})
    assert list(result) == ["patch_embedding.weight"]
    assert result["patch_embedding.weight"] is tensor


@pytest.mark.parametrize("source,target", [("model.weight", "model._orig_mod.weight"), ("model._orig_mod.weight", "model.weight")])
def test_compile_adapter_targets_requested_module_layout(source, target):
    state = {source: torch.ones(1), "head.weight": torch.zeros(1)}
    result = adapt_state_dict_prefixes(state, target_keys=[target, "head.weight"])
    assert set(result) == {target, "head.weight"}
    assert set(state) == {source, "head.weight"}


def test_compile_adapter_rejects_ambiguous_keys():
    with pytest.raises(ValueError, match="collision"):
        adapt_state_dict_prefixes({"model.weight": torch.ones(1), "model._orig_mod.weight": torch.zeros(1)})


def test_empty_wan_checkpoint_is_an_error():
    with pytest.raises(RuntimeError, match="no WAN model weights"):
        extract_wan_state_dict({"state_dict": {}})


def test_legacy_checkpoint_keeps_config_and_optimizer_objects(tmp_path):
    path = tmp_path / "legacy.ckpt"
    cfg = OmegaConf.create({"model": {"name": "toy"}})
    torch.save({"state_dict": {"model.weight": torch.ones(1)}, "cfg": cfg, "optimizer_states": [{"step": 3}]}, path)
    for loader in (load_checkpoint_weights_only, load_legacy_checkpoint):
        loaded = loader(path)
        assert loaded["cfg"].model.name == "toy"
        assert loaded["optimizer_states"][0]["step"] == 3


def test_runtime_modules_do_not_import_training():
    code = '''
import importlib.abc, sys
class BlockTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("vera.training", "lightning", "pytorch_lightning")):
            raise AssertionError("model runtime imported " + fullname)
sys.meta_path.insert(0, BlockTraining())
from vera.models.inverse_dynamics.loading import build_dynamics_model
from vera.models.wan.runtime_t2v import WanTextToVideoRuntime
from vera.models.wan.runtime_i2v import WanImageToVideoRuntime
model = build_dynamics_model({"name":"pure_transformer_action","image_size":[8,8],"model":{"patch_size":4,"embed_dim":8,"depth":1,"num_heads":2,"head_hidden_dim":8,"action_dim":2}})
assert model is not None
jacobian = build_dynamics_model({"name":"image_jacobian","image_size":[8,8],"model":{"name":"pure_transformer_jacobian","command_dim":2,"spatial_dim":2,"patch_size":4,"tokenizer_in_channels":3,"embed_dim":8,"depth":1,"num_heads":2,"head_hidden_dim":8}})
assert jacobian is not None
'''
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    result = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_direct_runtime_matches_training_state_and_actions():
    from vera.models.inverse_dynamics.loading import build_dynamics_model
    from vera.training.registry import resolve_algorithm_cfg, resolve_algorithm_instance

    cfg = OmegaConf.create({"name": "pure_transformer_action", "image_size": [8, 8], "model": {"patch_size": 4, "embed_dim": 8, "depth": 1, "num_heads": 2, "head_hidden_dim": 8, "action_dim": 2}})
    torch.manual_seed(431)
    trainer = resolve_algorithm_instance(resolve_algorithm_cfg(cfg)).eval()
    torch.manual_seed(431)
    runtime = build_dynamics_model(cfg).eval()
    assert list(trainer.state_dict()) == list(runtime.state_dict())
    for key, value in trainer.state_dict().items():
        torch.testing.assert_close(runtime.state_dict()[key], value, rtol=0, atol=0)
    first = torch.randn(2, 3, 8, 8)
    second = torch.randn(2, 3, 8, 8)
    torch.testing.assert_close(runtime.sample_action(first, second), trainer.sample_action(first, second), rtol=0, atol=0)
    result = runtime.load_state_dict(runtime._adapt_state_dict_for_compile(trainer.state_dict()), strict=True)
    assert not result.missing_keys and not result.unexpected_keys


def _tiny_wan_config():
    return OmegaConf.create({
        "num_train_timesteps": 10, "height": 8, "width": 8, "n_frames": 3,
        "gradient_checkpointing_rate": 0, "sample_solver": "unipc", "sample_steps": 2,
        "sample_shift": 1, "lang_guidance": 0, "neg_prompt": "", "hist_guidance": 0,
        "sliding_hist": 1, "diffusion_forcing": {"M": 1, "N": 2},
        "diffusion_type": "continuous", "skip_text_encoder": True,
        "load_prompt_embed": False, "load_video_latent": False, "logging": {}, "debug": False,
        "vae": {"stride": [1, 2, 2], "z_dim": 2, "ckpt_path": None, "compile": False, "mean": [0, 0], "std": [1, 1]},
        "text_encoder": {"text_len": 2, "text_dim": 4},
        "model": {"patch_size": [1, 2, 2], "ckpt_path": None, "tuned_ckpt_path": None,
            "model_type": "t2v", "in_dim": 2, "dim": 8, "ffn_dim": 16, "freq_dim": 4,
            "out_dim": 2, "num_heads": 2, "num_layers": 1, "window_size": [-1, -1],
            "qk_norm": True, "cross_attn_norm": True, "eps": 1e-6, "compile": False},
    })


@pytest.mark.parametrize("algorithm_name", ["image_jacobian", "jacobian_vanilla"])
def test_jacobian_runtime_matches_training_and_loads_compiled_keys(algorithm_name):
    from vera.models.inverse_dynamics.loading import build_dynamics_model
    from vera.models.inverse_dynamics.jacobian.base import InputObservation
    from vera.training.registry import resolve_algorithm_cfg, resolve_algorithm_instance

    cfg = OmegaConf.create({"name": algorithm_name, "image_size": [8, 8], "model": {"name": "pure_transformer_jacobian", "command_dim": 2, "spatial_dim": 2, "patch_size": 4, "tokenizer_in_channels": 3, "embed_dim": 8, "depth": 1, "num_heads": 2, "head_hidden_dim": 8}})
    torch.manual_seed(147)
    trainer = resolve_algorithm_instance(resolve_algorithm_cfg(cfg)).eval()
    torch.manual_seed(147)
    runtime = build_dynamics_model(cfg).eval()
    assert runtime.cfg.name == "image_jacobian"
    assert cfg.name == algorithm_name
    assert runtime.model.cfg.image_size == 8
    assert list(runtime.state_dict()) == list(trainer.state_dict())
    for key, value in trainer.state_dict().items():
        torch.testing.assert_close(runtime.state_dict()[key], value, rtol=0, atol=0)
    compiled = {key.replace("model.", "model._orig_mod.", 1): value for key, value in trainer.state_dict().items()}
    runtime.load_state_dict(runtime._adapt_state_dict_for_compile(compiled), strict=True)
    observation = InputObservation(torch.randn(2, 3, 8, 8))
    torch.testing.assert_close(runtime.model.compute_jacobian(observation), trainer.model.compute_jacobian(observation), rtol=0, atol=0)


def test_policy_reads_list_image_size_from_built_jacobian_model():
    from vera.models.inverse_dynamics.loading import build_dynamics_model
    from vera.policy.motion_policy import MotionPolicy

    # Released IDM configs give image_size as a list, which the built model keeps as a ListConfig.
    cfg = OmegaConf.create({"name": "image_jacobian", "image_size": [8, 8], "model": {"name": "pure_transformer_jacobian", "command_dim": 2, "spatial_dim": 2, "patch_size": 4, "tokenizer_in_channels": 3, "embed_dim": 8, "depth": 1, "num_heads": 2, "head_hidden_dim": 8}})
    policy = MotionPolicy.__new__(MotionPolicy)
    policy.device = torch.device("cpu")
    policy.dynamics_model = build_dynamics_model(cfg)
    assert policy.image_size_dynamics_model == (8, 8)
    rgb, widths = policy._resize_multiview_rgb(torch.rand(1, 3, 16, 32), [16, 16])
    assert rgb.shape == (1, 3, 8, 16) and widths == [8, 8]


def test_wan_runtime_preserves_training_state_layout_and_dtype(monkeypatch):
    import vera.models.wan.runtime_t2v as runtime_module
    from vera.training.tasks.wan.wan_t2v import WanTextToVideo

    class Component(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(2))

    monkeypatch.setattr(runtime_module, "WanModel", Component)
    monkeypatch.setattr(runtime_module, "video_vae_factory", Component)
    monkeypatch.setattr(runtime_module.WanTextToVideoRuntimeMixin, "build_scheduler", lambda self, is_training=True: (None, None))
    cfg = _tiny_wan_config()
    torch.manual_seed(712)
    runtime = runtime_module.WanTextToVideoRuntime(cfg)
    runtime.configure_model()
    torch.manual_seed(712)
    trainer = WanTextToVideo(cfg)
    trainer.configure_model()
    assert list(runtime.state_dict()) == list(trainer.state_dict())
    for key, value in trainer.state_dict().items():
        torch.testing.assert_close(runtime.state_dict()[key], value, rtol=0, atol=0)
    runtime.to(dtype=torch.bfloat16)
    trainer.to(dtype=torch.bfloat16)
    assert runtime.dtype == trainer.dtype == torch.bfloat16
    assert runtime.device == trainer.device == torch.device("cpu")
    result = runtime.load_state_dict(trainer.state_dict(), strict=True)
    assert not result.missing_keys and not result.unexpected_keys
