"""The WAN flow decoder task can be selected and trained through vera.main."""
import torch


def _compose(*overrides):
    from hydra import compose, initialize_config_module

    with initialize_config_module(config_module="vera.configurations", version_base=None):
        return compose(
            config_name="config_wan_combined_4env",
            overrides=["algorithm=wan_decoder", *overrides],
        )


def test_wan_decoder_recipe_selects_the_decoder_task():
    from vera.training.experiments.video_generation import VideoGenerationExperiment
    from vera.training.registry import ALGO_REGISTRY
    from vera.training.tasks.wan.wan_decoder import WanDecoder

    cfg = _compose()
    assert cfg.algorithm.name == "wan_decoder"
    assert cfg.algorithm.vae.out_channels == 2
    assert "wan_decoder" in VideoGenerationExperiment.compatible_algorithms
    assert ALGO_REGISTRY.get_impl("wan_decoder") is WanDecoder


def test_wan_decoder_builds_and_takes_a_training_step(monkeypatch):
    from vera.models.wan.modules import attention
    from vera.training.experiments.video_generation import VideoGenerationExperiment

    # Building the experiment switches off FlashAttention 3; keep that inside this test.
    monkeypatch.setattr(attention, "FLASH_ATTN_3_AVAILABLE", attention.FLASH_ATTN_3_AVAILABLE)
    cfg = _compose("algorithm.vae.ckpt_path=null")
    experiment = VideoGenerationExperiment(cfg)
    algo = experiment._build_algo()
    algo.configure_model()
    algo.log = lambda *args, **kwargs: None

    torch.manual_seed(0)
    batch = {
        "videos": torch.randn(1, 5, 3, 16, 16),
        "optical_flow": torch.randn(1, 4, 2, 16, 16),
        "optical_flow_valid_mask": torch.ones(1, 4, dtype=torch.bool),
    }
    loss = algo.training_step(batch, batch_idx=0)
    assert torch.isfinite(loss)
    loss.backward()
    assert algo.decoder_head.weight.grad is not None
    assert all(p.grad is None for p in algo.vae.encoder.parameters())
