"""Numerical parity with the previous package layout.

fixtures/previous_layout.pt holds outputs of the previous layout on seeded tiny CPU inputs,
recorded by fixtures/capture_previous_layout.py. These tests run the same inputs through the
new modules: IDM training losses, gradients and one optimizer step, profiling windows, the
Jacobian controller, multiview geometry helpers, WAN sampling and a direct IDM.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf


@pytest.fixture(scope="module", autouse=True)
def _one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def oracle():
    path = Path(__file__).parent / "fixtures" / "previous_layout.pt"
    return torch.load(path, map_location="cpu", weights_only=True)["fixtures"]


def _close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def _algorithm(fixture):
    from dacite import from_dict
    from vera.training.tasks.inverse_dynamics.jacobian.image_jacobian import ImageJacobian, ImageJacobianCfg

    algo = ImageJacobian(from_dict(ImageJacobianCfg, fixture["cfg"]))
    algo.set_dataset_metadata(fixture["metadata"])
    assert list(algo.state_dict()) == list(fixture["state_dict"])
    algo.load_state_dict(fixture["state_dict"], strict=True)
    return algo


@pytest.mark.parametrize("tracks_only", [False, True])
def test_jacobian_losses_diagnostics_gradients_and_optimizer(oracle, tracks_only):
    fixture = oracle["training"]
    algo = _algorithm(fixture)
    expected = oracle["tracks_only"] if tracks_only else fixture
    batch = fixture["batch"]
    if tracks_only:
        algo.cfg.supervision = "tracks"
        algo.cfg.flow_gradient_weight = 0.0
        algo.cfg.jacobian_tv_weight = 0.0
        batch = {key: value for key, value in batch.items() if key != "flow"}
    losses, metrics, total, output, diagnostics, _timing = algo._compute_loss(batch, collect_diagnostics=True)
    _close(losses, expected["losses"])
    _close(total, expected["total"])
    _close(diagnostics, expected["diagnostics"])
    if not tracks_only:
        _close(metrics, fixture["metrics"])
        _close(output.jacobian, fixture["output"]["jacobian"])
        _close(output.optical_flow, fixture["output"]["optical_flow"])
    returned = algo.training_step(batch, batch_idx=1)
    _close(returned["loss"], total)
    returned["loss"].backward()
    gradients = {key: value.grad for key, value in algo.named_parameters() if value.grad is not None}
    _close(gradients, expected["gradients"])
    if not tracks_only:
        optimizer = algo.configure_optimizers()["optimizer"]
        algo.optimizer_step(0, 1, optimizer, lambda: returned["loss"])
        _close(algo.state_dict(), fixture["after_optimizer"])


def test_one_lightning_training_batch_matches_optimizer_update(oracle, tmp_path):
    from lightning.pytorch import Trainer
    from torch.utils.data import DataLoader

    fixture = oracle["training"]
    algo = _algorithm(fixture)
    trainer = Trainer(
        accelerator="cpu", devices=1, max_steps=1, logger=False,
        enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False, num_sanity_val_steps=0, limit_val_batches=0,
        default_root_dir=str(tmp_path),
    )
    # batch_size=None keeps the fixture's explicit B, T, V axes.
    trainer.fit(algo, train_dataloaders=DataLoader([fixture["batch"]], batch_size=None))
    assert trainer.global_step == 1
    _close(algo.state_dict(), fixture["after_optimizer"])


def test_profiling_windows_open_and_close_on_the_same_steps(oracle):
    from vera.training.base import ProfilingCfg

    algo = _algorithm(oracle["training"])
    events = []

    class Recorder:
        def __enter__(self):
            events.append("enter")
            return self

        def step(self):
            events.append("step")

        def __exit__(self, *args):
            events.append("exit")

    algo.cfg.profiling = ProfilingCfg(
        enable=True, step_unit="batch", start_after_k_steps=1, every_k_steps=3,
        max_windows=2, warmup=0, active=2, export_to_chrome=False,
    )
    algo._build_profiler = Recorder
    algo.on_fit_start()
    states = []
    for step in range(7):
        algo.on_train_batch_end(None, None, step)
        states.append((algo._profiling_step_count, algo._profiling_windows_started,
                       algo._profiling_state, algo._profiling_window_steps))
    algo.on_fit_end()
    assert events == oracle["profiling"]["events"]
    assert states == [tuple(state) for state in oracle["profiling"]["states"]]


def test_weighted_controller_smoothing_reset_and_multiple_rhs(oracle):
    from vera.controller.jacobian import ControllerCfg, JacobianController, tikhonov_solve

    fixture = oracle["controller"]
    controller = JacobianController(ControllerCfg(**fixture["cfg"]))
    first = controller.solve(fixture["J"], fixture["y"], weights=fixture["weights"])
    second = controller.solve(fixture["J"], fixture["y2"], weights=fixture["weights"], lam_override=0.5)
    controller.reset()
    reset = controller.solve(fixture["J"], fixture["y2"], weights=fixture["weights"], lam_override=0.5)
    _close(first, fixture["first"])
    _close(second, fixture["second"])
    _close(reset, fixture["reset"])
    _close(tikhonov_solve(fixture["J"], fixture["matrix_y"], lam=0.3), fixture["matrix_result"])


def test_multiview_geometry_masks_resizing_and_diagnostics(oracle):
    from vera.policy.base_policy import PolicyObservation
    from vera.policy.motion_policy import MotionPolicy

    # Exercise the real methods without loading a planner or IDM.
    policy = object.__new__(MotionPolicy)
    policy.cfg = SimpleNamespace(control_view_keys=["right"])
    policy.device = torch.device("cpu")
    policy.dynamics_model = SimpleNamespace(cfg=SimpleNamespace(image_size=(4, 3)))
    policy.motion_planner = SimpleNamespace(cfg=SimpleNamespace(x_shape=(3, 4, 10)))
    obs = PolicyObservation(
        rgb=np.zeros((1, 4, 8, 3), dtype=np.float32), q_robot=None,
        view_keys=["left", "right"], view_widths=[3, 5],
    )
    fixture = oracle["multiview"]
    assert policy._view_widths_for_layout(13, obs) == fixture["resolved_widths"]
    _close(policy._map_x_between_view_layouts(fixture["x"], [3, 5], [4, 6]), fixture["mapped_x"])
    mask_kwargs = dict(device=policy.device, dtype=torch.float32)
    _close(policy._pixel_mask_for_view_indices(4, [3, 5], [1], **mask_kwargs), fixture["pixel_mask"])
    _close(policy._control_track_mask(obs, fixture["x"], [3, 5]), fixture["track_mask"])
    _close(policy._control_motion_mask(obs, 4, [3, 5], **mask_kwargs), fixture["motion_mask"])
    resized_rgb, widths = policy._resize_multiview_rgb(fixture["rgb"], [3, 5])
    assert widths == fixture["target_widths"]
    _close(resized_rgb, fixture["resized_rgb"])
    _close(policy._resize_multiview_flow(fixture["flow"], [3, 5], widths), fixture["resized_flow"])
    _close(policy._resize_context_rgb(fixture["context"].numpy()), fixture["context_rgb"])
    assert policy._debug_dump_label_from_value(["Pick cup", None, "right", "extra"]) == fixture["label"]
    assert policy._debug_dump_slug(["Pick cup", "right"], fallback="none") == fixture["slug"]
    frames = torch.arange(3 * 3 * 4 * 4).reshape(3, 3, 4, 4).float() / 150
    assert policy._adjacent_frame_mad_summary(frames) == fixture["summary"]


def _wan(oracle, training, monkeypatch):
    import vera.models.wan.modules.attention as attention
    from vera.models.wan.modules.model import WanModel
    from vera.models.wan.runtime_t2v import WanTextToVideoRuntime
    from vera.training.tasks.wan.wan_t2v import WanTextToVideo

    fixture = oracle["wan"]
    monkeypatch.setattr(attention, "FLASH_ATTN_2_AVAILABLE", False)
    monkeypatch.setattr(attention, "FLASH_ATTN_3_AVAILABLE", False)
    cls = WanTextToVideo if training else WanTextToVideoRuntime
    algorithm = cls(OmegaConf.create(fixture["cfg"]))
    algorithm.model = WanModel(
        model_type="t2v", patch_size=(1, 2, 2), text_len=2, in_dim=4, dim=16, ffn_dim=32,
        freq_dim=8, text_dim=4, out_dim=4, num_heads=2, num_layers=2, window_size=(-1, -1),
        qk_norm=True, cross_attn_norm=True, eps=1e-6,
    )
    algorithm.vae_mean = torch.zeros(4)
    algorithm.vae_inv_std = torch.ones(4)
    assert list(algorithm.state_dict()) == list(fixture["state_dict"])
    algorithm.load_state_dict(fixture["state_dict"], strict=True)
    return algorithm.eval()


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("method", ["sample_seq", "sample_seq_v2"])
def test_wan_sampling_matches_previous_layout(oracle, training, method, monkeypatch):
    algorithm = _wan(oracle, training, monkeypatch)
    fixture = oracle["wan"]
    torch.manual_seed(953)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        actual = getattr(algorithm, method)(fixture["context"].clone(), fixture["prompt"].clone())
    torch.testing.assert_close(actual, fixture[method], rtol=0, atol=0)


def test_wan_training_noise_matches_previous_layout(oracle, monkeypatch):
    algorithm = _wan(oracle, True, monkeypatch)
    fixture = oracle["wan"]
    torch.manual_seed(135)
    np.random.seed(135)
    actual = algorithm.add_training_noise(fixture["clean_window"].clone(), 1)
    for result, expected in zip(actual, fixture["training_noise"]):
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("runtime", [False, True])
def test_direct_idm_actions_match_previous_layout(oracle, runtime):
    from vera.models.inverse_dynamics.loading import build_dynamics_model
    from vera.training.registry import resolve_algorithm_cfg, resolve_algorithm_instance

    fixture = oracle["direct_idm"]
    cfg = OmegaConf.create(fixture["cfg"])
    model = build_dynamics_model(cfg) if runtime else resolve_algorithm_instance(resolve_algorithm_cfg(cfg))
    model.load_state_dict(fixture["state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        action = model.sample_action(fixture["first"], fixture["second"])
    torch.testing.assert_close(action, fixture["action"], rtol=0, atol=0)
