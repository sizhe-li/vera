"""Capture outputs of the previous package layout for test_previous_layout_parity.py.

Run against a checkout of the previous layout (public commit e9bf1c8):

    PYTHONPATH=/path/to/previous/checkout python capture_previous_layout.py previous_layout.pt

Inputs are seeded synthetic tensors and tiny randomly initialized networks on CPU; no
downloaded weights or datasets are used.
"""
import sys
from types import SimpleNamespace

import numpy as np
import torch
from dacite import from_dict
from omegaconf import OmegaConf

torch.set_num_threads(1)

IMAGE_JACOBIAN_CFG = {
    "name": "image_jacobian",
    "lr": 1e-3,
    "robot_name": "",
    "compile": False,
    "image_size": [8, 8],
    "model": {
        "name": "pure_transformer_jacobian",
        "command_dim": 3,
        "spatial_dim": 2,
        "image_size": 8,
        "patch_size": 4,
        "tokenizer_in_channels": 6,
        "embed_dim": 16,
        "depth": 2,
        "num_heads": 4,
        "mlp_ratio": 2,
        "head_hidden_dim": 8,
    },
    "supervision": "flow+tracks",
    "flow_loss": "charbonnier",
    "motion_aware_flow_weighting": True,
    "motion_aware_moving_weight": 4.0,
    "view_flow_balance_mode": "active_pixels",
    "inverse_action_weight": 0.1,
    "inverse_action_damping": 0.1,
    "flow_gradient_weight": 0.02,
    "jacobian_tv_weight": 0.03,
}
METADATA = {"view_names": ["left", "right"], "oflow_scale": 0.7, "du_scale": 1.0,
            "flow_normalization_mode": "scale"}


def _training_batch(generator):
    b, t, v, n, size = 1, 2, 2, 5, 8
    xy = torch.randint(0, size, (b, t, v, n, 2), generator=generator)
    idx = xy[..., 1] * size + xy[..., 0]
    valid = (torch.rand(b, t, v, n, generator=generator) > 0.3).long()
    idx = torch.where(valid > 0, idx, torch.full_like(idx, -1))
    return {
        "rgb": torch.rand(b, t, v, 3, size, size, generator=generator),
        "du": torch.randn(b, t, 3, generator=generator),
        "flow": 0.2 * torch.randn(b, t, v, 2, size, size, generator=generator),
        "tracks": {
            "idx_src": idx,
            "xy_src": xy.float(),
            "disp": 0.1 * torch.randn(b, t, v, n, 2, generator=generator),
            "valid": valid,
        },
    }


def _image_jacobian(cfg_dict, state_dict=None):
    from vera.idm.jacobian.image_jacobian import ImageJacobian, ImageJacobianCfg

    algo = ImageJacobian(from_dict(ImageJacobianCfg, cfg_dict))
    algo.set_dataset_metadata(METADATA)
    if state_dict is not None:
        algo.load_state_dict(state_dict, strict=True)
    return algo


def capture_training():
    torch.manual_seed(1700)
    algo = _image_jacobian(IMAGE_JACOBIAN_CFG)
    state_dict = {k: v.detach().clone() for k, v in algo.state_dict().items()}
    batch = _training_batch(torch.Generator().manual_seed(1701))
    out = {"cfg": IMAGE_JACOBIAN_CFG, "metadata": METADATA, "batch": batch, "state_dict": state_dict}

    def run(algo, batch):
        losses, metrics, total, output, diagnostics, _ = algo._compute_loss(batch, collect_diagnostics=True)
        returned = algo.training_step(batch, batch_idx=1)
        returned["loss"].backward()
        gradients = {k: p.grad.detach().clone() for k, p in algo.named_parameters() if p.grad is not None}
        return losses, metrics, total, output, diagnostics, returned, gradients

    losses, metrics, total, output, diagnostics, returned, gradients = run(algo, batch)
    optimizer = algo.configure_optimizers()["optimizer"]
    algo.optimizer_step(0, 1, optimizer, lambda: returned["loss"])
    out.update(
        losses=losses, metrics=metrics, total=total, diagnostics=diagnostics, gradients=gradients,
        output={"jacobian": output.jacobian.detach(), "optical_flow": output.optical_flow.detach()},
        after_optimizer={k: v.detach().clone() for k, v in algo.state_dict().items()},
    )

    tracks_cfg = dict(IMAGE_JACOBIAN_CFG, supervision="tracks", flow_gradient_weight=0.0, jacobian_tv_weight=0.0)
    algo = _image_jacobian(tracks_cfg, state_dict)
    tracks_batch = {k: v for k, v in batch.items() if k != "flow"}
    losses, _, total, _, diagnostics, _, gradients = run(algo, tracks_batch)
    tracks_only = {"losses": losses, "total": total, "diagnostics": diagnostics, "gradients": gradients}
    return out, tracks_only


def capture_profiling(state_dict):
    from vera.idm.common.base_pytorch_algo import ProfilingCfg

    algo = _image_jacobian(IMAGE_JACOBIAN_CFG, state_dict)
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
    return {"events": events, "states": states}


def capture_controller():
    from vera.policy.motion_policy_types import ControllerCfg, JacobianController, tikhonov_solve

    g = torch.Generator().manual_seed(2300)
    J = torch.randn(2, 8, 3, generator=g)
    y = torch.randn(2, 8, generator=g)
    y2 = torch.randn(2, 8, generator=g)
    weights = (torch.rand(2, 8, generator=g) > 0.2).float()
    matrix_y = torch.randn(2, 8, 2, generator=g)
    cfg = {"lam": 0.3, "action_scale": 1.0, "clip_du": 1.0, "smoothing": 0.6, "weight_flow_thresh": 0.0}
    controller = JacobianController(ControllerCfg(**cfg))
    first = controller.solve(J, y, weights=weights)
    second = controller.solve(J, y2, weights=weights, lam_override=0.5)
    controller.reset()
    reset = controller.solve(J, y2, weights=weights, lam_override=0.5)
    return {
        "cfg": cfg, "J": J, "y": y, "y2": y2, "weights": weights, "matrix_y": matrix_y,
        "first": first, "second": second, "reset": reset,
        "matrix_result": tikhonov_solve(J, matrix_y, lam=0.3),
    }


def capture_multiview():
    from vera.policy.base_policy import PolicyObservation
    from vera.policy.motion_policy import MotionPolicy

    policy = object.__new__(MotionPolicy)
    policy.cfg = SimpleNamespace(control_view_keys=["right"])
    policy.device = torch.device("cpu")
    policy.dynamics_model = SimpleNamespace(cfg=SimpleNamespace(image_size=(4, 3)))
    policy.motion_planner = SimpleNamespace(cfg=SimpleNamespace(x_shape=(3, 4, 10)))
    obs = PolicyObservation(
        rgb=np.zeros((1, 4, 8, 3), dtype=np.float32), q_robot=None,
        view_keys=["left", "right"], view_widths=[3, 5],
    )
    g = torch.Generator().manual_seed(2400)
    x = torch.tensor([-1.0, 0.0, 1.5, 2.9, 3.0, 4.2, 7.9, 9.0])
    rgb = torch.rand(1, 3, 4, 8, generator=g)
    flow = 2.0 * torch.randn(1, 2, 4, 8, generator=g)
    context = (torch.rand(2, 4, 8, 3, generator=g) * 191).to(torch.uint8)
    mask_kwargs = dict(device=policy.device, dtype=torch.float32)
    resized_rgb, target_widths = policy._resize_multiview_rgb(rgb, [3, 5])
    frames = torch.arange(3 * 3 * 4 * 4).reshape(3, 3, 4, 4).float() / 150
    return {
        "x": x, "rgb": rgb, "flow": flow, "context": context,
        "resolved_widths": policy._view_widths_for_layout(13, obs),
        "mapped_x": policy._map_x_between_view_layouts(x, [3, 5], [4, 6]),
        "pixel_mask": policy._pixel_mask_for_view_indices(4, [3, 5], [1], **mask_kwargs),
        "track_mask": policy._control_track_mask(obs, x, [3, 5]),
        "motion_mask": policy._control_motion_mask(obs, 4, [3, 5], **mask_kwargs),
        "resized_rgb": resized_rgb,
        "target_widths": target_widths,
        "resized_flow": policy._resize_multiview_flow(flow, [3, 5], target_widths),
        "context_rgb": policy._resize_context_rgb(context.numpy()),
        "label": policy._debug_dump_label_from_value(["Pick cup", None, "right", "extra"]),
        "slug": policy._debug_dump_slug(["Pick cup", "right"], fallback="none"),
        "summary": policy._adjacent_frame_mad_summary(frames),
    }


WAN_CFG = {
    "num_train_timesteps": 10, "height": 8, "width": 8, "n_frames": 5,
    "gradient_checkpointing_rate": 0, "sample_solver": "unipc", "sample_steps": 3,
    "sample_shift": 1, "lang_guidance": 0, "neg_prompt": "", "hist_guidance": 0,
    "sliding_hist": 1, "diffusion_forcing": {"M": 1, "N": 2, "clean_hist_prob": 0.5},
    "diffusion_type": "continuous", "skip_text_encoder": True,
    "load_prompt_embed": False, "load_video_latent": False, "logging": {}, "debug": False,
    "vae": {"stride": [4, 2, 2], "z_dim": 4, "ckpt_path": None, "compile": False,
            "mean": [0, 0, 0, 0], "std": [1, 1, 1, 1]},
    "text_encoder": {"text_len": 2, "text_dim": 4},
    "model": {"patch_size": [1, 2, 2], "ckpt_path": None, "tuned_ckpt_path": None,
              "model_type": "t2v", "in_dim": 4, "dim": 16, "ffn_dim": 32, "freq_dim": 8,
              "out_dim": 4, "num_heads": 2, "num_layers": 2, "window_size": [-1, -1],
              "qk_norm": True, "cross_attn_norm": True, "eps": 1e-6, "compile": False},
}
WAN_MODEL_KWARGS = dict(
    model_type="t2v", patch_size=(1, 2, 2), text_len=2, in_dim=4, dim=16, ffn_dim=32,
    freq_dim=8, text_dim=4, out_dim=4, num_heads=2, num_layers=2, window_size=(-1, -1),
    qk_norm=True, cross_attn_norm=True, eps=1e-6,
)


def capture_wan():
    from vera.video_model.algorithms.wan.modules import attention
    from vera.video_model.algorithms.wan.modules.model import WanModel
    from vera.video_model.algorithms.wan.wan_t2v import WanTextToVideo

    attention.FLASH_ATTN_2_AVAILABLE = False
    attention.FLASH_ATTN_3_AVAILABLE = False
    algo = WanTextToVideo(OmegaConf.create(WAN_CFG))
    torch.manual_seed(784)
    algo.model = WanModel(**WAN_MODEL_KWARGS)
    algo.vae_mean = torch.zeros(4)
    algo.vae_inv_std = torch.ones(4)
    algo.eval()
    g = torch.Generator().manual_seed(785)
    out = {
        "cfg": WAN_CFG,
        "state_dict": {k: v.detach().clone() for k, v in algo.state_dict().items()},
        "context": torch.randn(1, 4, 2, 4, 4, generator=g),
        "prompt": torch.randn(1, 2, 4, generator=g),
        "clean_window": torch.randn(1, 4, 2, 4, 4, generator=g),
    }
    for method in ("sample_seq", "sample_seq_v2"):
        torch.manual_seed(953)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            out[method] = getattr(algo, method)(out["context"].clone(), out["prompt"].clone())
    torch.manual_seed(135)
    np.random.seed(135)
    out["training_noise"] = algo.add_training_noise(out["clean_window"].clone(), 1)
    return out


def capture_direct_idm():
    from vera.idm.registry import resolve_algorithm_cfg, resolve_algorithm_instance

    cfg = {"name": "pure_transformer_action", "image_size": [8, 8],
           "model": {"patch_size": 4, "embed_dim": 8, "depth": 1, "num_heads": 2,
                     "head_hidden_dim": 8, "action_dim": 2}}
    torch.manual_seed(1500)
    algo = resolve_algorithm_instance(resolve_algorithm_cfg(OmegaConf.create(cfg))).eval()
    g = torch.Generator().manual_seed(1501)
    first = torch.rand(2, 3, 8, 8, generator=g)
    second = torch.rand(2, 3, 8, 8, generator=g)
    with torch.no_grad():
        action = algo.sample_action(first, second)
    return {"cfg": cfg, "state_dict": algo.state_dict(), "first": first, "second": second, "action": action}


if __name__ == "__main__":
    training, tracks_only = capture_training()
    fixtures = {
        "training": training,
        "tracks_only": tracks_only,
        "profiling": capture_profiling(training["state_dict"]),
        "controller": capture_controller(),
        "multiview": capture_multiview(),
        "wan": capture_wan(),
        "direct_idm": capture_direct_idm(),
    }
    torch.save({"torch_version": str(torch.__version__), "fixtures": fixtures}, sys.argv[1])
