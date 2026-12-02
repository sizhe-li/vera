"""The PushT DFoT planner task builds from its recipe and runs the training-loop hooks on CPU."""
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf, open_dict

TINY_BACKBONE = [
    "algorithm.backbone.network_size=4",
    "algorithm.backbone.dim_mults=[1]",
    "algorithm.backbone.attn_resolutions=[]",
]


def _compose(overrides=()):
    from hydra import compose, initialize_config_module

    with initialize_config_module(config_module="vera.configurations", version_base=None):
        return compose(config_name="config_pusht_dfot_planner", overrides=TINY_BACKBONE + list(overrides))


@pytest.fixture
def cpu_attention(monkeypatch):
    # The U-Net attention blocks read the CUDA device properties when they are built.
    if not torch.cuda.is_available():
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda device: SimpleNamespace(major=0, minor=0)
        )


def _build(algo_cfg):
    from vera.training.registry import resolve_algorithm_cfg, resolve_algorithm_instance

    return resolve_algorithm_instance(resolve_algorithm_cfg(algo_cfg))


class _Recorder:
    def __init__(self, events):
        self.events = events

    def __enter__(self):
        self.events.append("enter")
        return self

    def step(self):
        self.events.append("step")

    def __exit__(self, *args):
        self.events.append("exit")


def _run_training_hooks(algo):
    events = []
    algo._build_profiler = lambda: _Recorder(events)
    algo.on_fit_start()
    algo.on_train_batch_end(None, None, 0)
    optimizer = torch.optim.SGD(algo.parameters(), lr=0.0)
    algo.optimizer_step(0, 0, optimizer, lambda: None)
    algo.on_fit_end()
    return events


def test_dfot_planner_task_runs_the_training_hooks(cpu_attention):
    cfg = _compose([
        "algorithm.profiling.enable=true",
        "algorithm.profiling.start_after_k_steps=0",
        "algorithm.profiling.warmup=0",
        "algorithm.profiling.active=1",
    ])
    algo = _build(cfg.algorithm)
    assert type(algo).__name__ == "DFoTMotionPolicyJoint"
    assert _run_training_hooks(algo) == ["enter", "step", "exit"]
    assert algo._profiling_step_count == 1
    assert algo._profiling_state == "done"


def test_dfot_planner_task_without_a_profiling_block(cpu_attention):
    # Run configs saved before the profiling block moved into the algorithm config lack it.
    algo_cfg = _compose().algorithm
    with open_dict(algo_cfg):
        del algo_cfg["profiling"]
    algo = _build(algo_cfg)
    assert _run_training_hooks(algo) == []
    assert algo._profiling_state == "idle"


def test_profiling_settings_live_in_the_algorithm_config():
    cfg = _compose()
    assert "profiling" not in cfg.experiment
    assert OmegaConf.to_container(cfg.algorithm.profiling)["enable"] is False


def test_dfot_planner_task_accepts_the_keys_of_older_run_configs(cpu_attention):
    # The run config published with the pusht-dfot checkpoint still carries these keys.
    algo_cfg = _compose().algorithm
    with open_dict(algo_cfg):
        algo_cfg.replacement = "noisy_scale"
        algo_cfg.vae = {"pretrained_path": None, "use_fp16": True, "batch_size": 2}
        algo_cfg.tasks.interpolation = {
            "enabled": False, "history_guidance": {"name": "conditional"}, "max_batch_size": None,
        }
        algo_cfg.logging.update({
            "metrics": ["fvd"], "metrics_batch_size": 16, "n_metrics_frames": None,
            "raw_dir": None, "sanity_generation": False,
        })
    algo = _build(algo_cfg)
    assert algo.tasks == ["prediction"]


def test_dfot_planner_recipe_has_no_unread_keys():
    algo_cfg = _compose().algorithm
    assert "vae" not in algo_cfg and "replacement" not in algo_cfg
    assert list(algo_cfg.tasks) == ["prediction"]
    assert set(algo_cfg.logging) == {"deterministic", "loss_freq", "grad_norm_freq", "max_num_videos"}


def test_dfot_planner_task_refuses_the_fourier_noise_embedding(cpu_attention):
    algo_cfg = _compose().algorithm
    with open_dict(algo_cfg):
        algo_cfg.backbone.use_fourier_noise_embedding = True
    with pytest.raises(ValueError, match="use_fourier_noise_embedding"):
        _build(algo_cfg)


@pytest.mark.parametrize("backbone", ["dit3d", "u_vit3d"])
def test_dfot_planner_task_refuses_backbones_other_than_the_u_net(backbone):
    algo_cfg = _compose().algorithm
    algo_cfg.backbone.name = backbone
    with pytest.raises(ValueError, match="u_net3d"):
        _build(algo_cfg)
