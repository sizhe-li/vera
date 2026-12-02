"""The policy config each server builder resolves, with the policy class replaced by a stub.

Each expected config lists only the fields that differ from the dataclass defaults; paths
under the test's temporary folder are written as ``<tmp>``."""
from __future__ import annotations

import dataclasses
import importlib
import os
from pathlib import Path

import pytest
import torch
import yaml

_IMPORT_TIME_ENV = (
    "VERA_PUSHT_PLANNER_CKPT", "VERA_PUSHT_DYNAMICS_CKPT", "VERA_PUSHT_MOTION_PLAN_SCALE",
    "VERA_PUSHT_ACTION_SCALE", "VERA_PUSHT_LAM", "VERA_PUSHT_CLIP_DU", "VERA_PUSHT_SMOOTHING",
    "VERA_PUSHT_ACTION_CHUNK_HORIZON", "VERA_PUSHT_N_ACTION_STEPS", "VERA_PUSHT_PLANNER_STEPS",
    "VERA_PUSHT_TRACKER_BACKEND", "VERA_DYNAMICS_ENTITY", "VERA_DYNAMICS_PROJECT",
    "VERA_DYNAMICS_RUN_ID", "VERA_MIMICGEN_DYNAMICS_CKPT", "VERA_DROID_DYNAMICS_CKPT",
    "VERA_ALLEGRO_DYNAMICS_CKPT",
)
_CALL_TIME_ENV = (
    "VERA_TRACKER_BACKEND", "VERA_MOTION_PLAN_SCALE", "VERA_N_ACTION_STEPS", "VERA_ALLEGRO_CONTROL_VIEWS",
)


class _Stub:
    def __init__(self, cfg, device=None):
        self.cfg = cfg
        self.device = device


def _non_default(obj):
    if not dataclasses.is_dataclass(obj):
        return obj
    out = {"type": type(obj).__name__}
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        if f.default is not dataclasses.MISSING:
            default = f.default
        elif f.default_factory is not dataclasses.MISSING:
            default = f.default_factory()
        else:
            out[f.name] = _non_default(value)
            continue
        if type(value) is not type(default) or value != default:
            out[f.name] = _non_default(value)
    return out


def _relative(value, tmp):
    if isinstance(value, dict):
        return {k: _relative(v, tmp) for k, v in value.items()}
    if isinstance(value, list):
        return [_relative(v, tmp) for v in value]
    if isinstance(value, str):
        return value.replace(str(tmp), "<tmp>")
    return value


def _snapshot(policy, tmp):
    assert isinstance(policy, _Stub)
    return _relative(_non_default(policy.cfg), tmp)


@pytest.fixture
def builder(monkeypatch, tmp_path):
    set_at_import = [name for name in _IMPORT_TIME_ENV if name in os.environ]
    if set_at_import:
        pytest.skip(f"builder defaults read at import time are overridden: {set_at_import}")
    for name in _CALL_TIME_ENV:
        monkeypatch.delenv(name, raising=False)

    def load(embodiment, policy_attr, *, local_idm=None):
        mod = importlib.import_module(f"vera.server.start_server_{embodiment}")
        monkeypatch.setattr(mod, policy_attr, _Stub)
        if local_idm is not None:
            ckpt = tmp_path / "idm" / "model.ckpt"
            if local_idm:
                ckpt.parent.mkdir(exist_ok=True)
                ckpt.write_bytes(b"")
            monkeypatch.setattr(mod, "DEFAULT_DYNAMICS_CKPT", str(ckpt))
        return mod

    return load


def _algo_config(tmp_path, *, context=None, name="algo_config", **algorithm):
    algo = {"vae": {"stride": [4, 8, 8]}, "diffusion_forcing": {"N": 6, "M": 4}, **algorithm}
    if context is not None:
        algo["inference"] = {"context_pixel_frames": context}
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump({"algorithm": algo}))
    return str(path)


_CPU = torch.device("cpu")


def _wandb_idm(run_id):
    return {
        "type": "DynamicsCfg",
        "ckpt": {"type": "ModelCheckpoint", "entity": "your-wandb-entity", "project": "jacobian-learning", "run_id": run_id},
    }


_LOCAL_IDM = {"type": "DynamicsCfg", "ckpt_path": "<tmp>/idm/model.ckpt"}
_WAN_CONTROLLER = {"type": "ControllerCfg", "lam": 0.0, "clip_du": 10000.0}


# ---------------------------------------------------------------------------
# PushT
# ---------------------------------------------------------------------------
def _pusht_ckpts(tmp_path, planner_sidecar="run_config.yaml"):
    for sub in ("planner", "idm"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "model.ckpt").write_bytes(b"")
    if planner_sidecar:
        (tmp_path / "planner" / planner_sidecar).write_text("{}")
    (tmp_path / "idm" / "config.yaml").write_text("{}")
    return str(tmp_path / "planner" / "model.ckpt"), str(tmp_path / "idm" / "model.ckpt")


_PUSHT = {
    "type": "MotionPolicyCfg",
    "name": "motion_policy",
    "motion_planner": {"type": "PlannerCfg", "ckpt_path": "<tmp>/planner/model.ckpt"},
    "dynamics_model": {"type": "DynamicsCfg", "ckpt_path": "<tmp>/idm/model.ckpt"},
    "controller": {"type": "ControllerCfg", "lam": 5.0, "action_scale": 8.0, "clip_du": 10000.0},
    "motion_plan_scale": 30.0,
    "action_chunk_horizon": 3,
    "n_action_steps": 2,
}


@pytest.mark.parametrize("steps", [None, 7])
def test_pusht_builder(builder, tmp_path, steps):
    mod = builder("pusht", "MotionPolicy")
    planner, idm = _pusht_ckpts(tmp_path)
    policy = mod.build_policy(_CPU, planner_ckpt=planner, dynamics_ckpt=idm, sample_steps=steps)
    expected = dict(_PUSHT)
    if steps is not None:
        expected["motion_planner"] = {**_PUSHT["motion_planner"], "diffusion_sampling_timesteps": steps}
    assert _snapshot(policy, tmp_path) == expected
    assert policy.cfg.save_artifacts is False


def test_pusht_builder_default_checkpoints(builder, tmp_path, monkeypatch):
    mod = builder("pusht", "MotionPolicy")
    planner, idm = _pusht_ckpts(tmp_path)
    monkeypatch.setattr(mod, "DEFAULT_PLANNER_CKPT", planner)
    monkeypatch.setattr(mod, "DEFAULT_DYNAMICS_CKPT", idm)
    assert _snapshot(mod.build_policy(_CPU), tmp_path) == _PUSHT


def test_pusht_builder_requires_checkpoints_and_sidecars(builder, tmp_path):
    mod = builder("pusht", "MotionPolicy")
    planner, idm = _pusht_ckpts(tmp_path, planner_sidecar=None)
    with pytest.raises(FileNotFoundError, match="sidecar"):
        mod.build_policy(_CPU, planner_ckpt=planner, dynamics_ckpt=idm)
    with pytest.raises(FileNotFoundError, match="checkpoint missing"):
        mod.build_policy(_CPU, planner_ckpt=str(tmp_path / "none.ckpt"), dynamics_ckpt=idm)


# ---------------------------------------------------------------------------
# MimicGen
# ---------------------------------------------------------------------------
_MIMICGEN_POLICY = {
    "adaptive_controller": {
        "type": "AdaptiveControllerCfg",
        "enabled": True,
        "mode": "state_delta_grouped",
        "use_track_mismatch_for_lam": False,
        "grouped_action_ema_alpha": 0.18,
        "grouped_action_step_up": 0.08,
        "grouped_action_step_down": 0.18,
        "translation_gain_min_scale": 0.45,
        "translation_gain_max_scale": 1.2,
        "rotation_gain_min_scale": 0.45,
        "rotation_gain_max_scale": 1.2,
        "gripper_gain_min_scale": 0.85,
        "gripper_gain_max_scale": 1.2,
    },
    "gripper_thresh": 0.18,
    "gripper_close_thresh": 0.18,
    "gripper_open_thresh": 0.18,
    "gripper_deadband_thresh": 0.12,
    "gripper_min_hold_steps": 15,
    "action_scale_translation": 0.12,
    "action_scale_yaw": 1.0 / 45.0,
}


def _mimicgen(planner, idm, **policy):
    return {
        "type": "MotionPolicyGripperCfg",
        "name": "motion_policy_gripper",
        "motion_planner": {
            "type": "PlannerCfg",
            "algorithm_config_path": "<tmp>/algo_config.yaml",
            "flow_planner_data_root": "<tmp>/fp",
            **planner,
        },
        "dynamics_model": idm,
        "controller": _WAN_CONTROLLER,
        **_MIMICGEN_POLICY,
        **policy,
    }


def test_mimicgen_builder_with_local_idm(builder, tmp_path):
    mod = builder("mimicgen", "MotionPolicyGripper", local_idm=True)
    policy = mod.build_policy(
        _CPU, algo_config_path=_algo_config(tmp_path, context=13, sample_steps=10),
        flow_planner_data_root=str(tmp_path / "fp"),
    )
    assert _snapshot(policy, tmp_path) == _mimicgen(
        {"diffusion_sampling_timesteps": 10, "tracker_backend": "cotracker"}, _LOCAL_IDM,
        context_frames=13, control_view_keys=["agentview_image", "robot0_eye_in_hand_image"],
        debug_dump_model_name=tmp_path.name,  # the folder of algo_config.yaml
    )


def test_mimicgen_builder_with_wandb_idm_and_overrides(builder, tmp_path):
    mod = builder("mimicgen", "MotionPolicyGripper", local_idm=False)
    policy = mod.build_policy(
        _CPU, algo_config_path=_algo_config(tmp_path), flow_planner_data_root=str(tmp_path / "fp"),
        sample_steps_override=5, tracker_backend="megaflow", control_view_keys=["agentview_image"],
        dynamics_run_id="run1",
    )
    assert _snapshot(policy, tmp_path) == _mimicgen(
        {"diffusion_sampling_timesteps": 5, "tracker_backend": "megaflow"}, _wandb_idm("run1"),
        context_frames=21, control_view_keys=["agentview_image"],  # 1 + (N - 1) * stride
        debug_dump_model_name=tmp_path.name,
    )


def test_mimicgen_builder_environment_overrides(builder, tmp_path, monkeypatch):
    mod = builder("mimicgen", "MotionPolicyGripper", local_idm=True)
    monkeypatch.setenv("VERA_TRACKER_BACKEND", "alltracker")
    monkeypatch.setenv("VERA_MOTION_PLAN_SCALE", "2.5")
    monkeypatch.setenv("VERA_N_ACTION_STEPS", "6")
    cfg = mod.build_policy(_CPU, algo_config_path=_algo_config(tmp_path)).cfg
    assert cfg.motion_planner.tracker_backend == "alltracker"
    assert cfg.motion_plan_scale == 2.5 and cfg.n_action_steps == 6


# ---------------------------------------------------------------------------
# DROID
# ---------------------------------------------------------------------------
def _droid(planner, idm, **policy):
    return {
        "type": "MotionPolicyDroidNativeCfg",
        "name": "motion_policy_droid_native",
        "motion_planner": {"type": "PlannerCfg", "flow_planner_data_root": "<tmp>/fp", **planner},
        "dynamics_model": idm,
        "controller": _WAN_CONTROLLER,
        "motion_plan_scale": 3.0,
        "n_action_steps": 16,
        "control_view_keys": ["varied_1", "varied_2", "hand"],
        **policy,
    }


def test_droid_builder_with_local_idm(builder, tmp_path):
    mod = builder("droid", "MotionPolicyDroidNative", local_idm=True)
    algo = _algo_config(
        tmp_path, context=13, name="droid_recipe", sample_steps=12, lang_guidance=2.0, hist_guidance=1.0
    )
    policy = mod.build_policy(_CPU, algo_config_path=algo, flow_planner_data_root=str(tmp_path / "fp"))
    assert _snapshot(policy, tmp_path) == _droid(
        {"algorithm_config_path": "<tmp>/droid_recipe.yaml", "diffusion_sampling_timesteps": 12},
        _LOCAL_IDM, context_frames=13, debug_dump_model_name="droid_recipe",
    )


def test_droid_builder_with_wandb_idm_and_overrides(builder, tmp_path):
    mod = builder("droid", "MotionPolicyDroidNative", local_idm=False)
    policy = mod.build_policy(
        _CPU, algo_config_path=_algo_config(tmp_path), flow_planner_data_root=str(tmp_path / "fp"),
        dynamics_run_id="run2", text_conditioning="pick up the cup", sample_steps_override=3,
        tracker_backend="cotracker", cotracker_grid_size=10, megaflow_num_reg_refine=4,
    )
    assert _snapshot(policy, tmp_path) == _droid(
        {
            "algorithm_config_path": "<tmp>/algo_config.yaml",
            "diffusion_sampling_timesteps": 3,
            "tracker_backend": "cotracker",
            "cotracker_grid_size": 10,
            "megaflow_num_reg_refine": 4,
        },
        _wandb_idm("run2"), context_frames=9,  # no context field: 1 + 2 * stride
        debug_dump_model_name=tmp_path.name, text_conditioning="pick up the cup",
    )


def test_droid_builder_rejects_a_context_that_does_not_fit_the_vae_stride(builder, tmp_path):
    mod = builder("droid", "MotionPolicyDroidNative", local_idm=True)
    with pytest.raises(ValueError, match="not VAE-temporally valid"):
        mod.build_policy(_CPU, algo_config_path=_algo_config(tmp_path, context=12))


def test_droid_builder_writes_guidance_overrides_to_a_new_config(builder, tmp_path):
    mod = builder("droid", "MotionPolicyDroidNative", local_idm=True)
    algo = _algo_config(tmp_path, lang_guidance=2.0, hist_guidance=1.0)
    cfg = mod.build_policy(_CPU, algo_config_path=algo, lang_guidance_override=3.0).cfg
    written = cfg.motion_planner.algorithm_config_path
    assert written != algo
    saved = yaml.safe_load(open(written))
    assert saved["lang_guidance"] == 3.0 and saved["hist_guidance"] == 1.0
    assert yaml.safe_load(open(algo))["algorithm"]["lang_guidance"] == 2.0
    os.unlink(written)


def test_droid_debug_dump_model_name(tmp_path):
    from omegaconf import OmegaConf

    from vera.server.builder_utils import infer_debug_dump_model_name

    def name(path, **cfg):
        return infer_debug_dump_model_name(path, OmegaConf.create(cfg))

    assert name("/x/droid_recipe.yaml") == "droid_recipe"
    assert name("/x/droid_recipe.yaml", debug_dump_model_name="explicit") == "explicit"
    assert name("/ckpts/mimicgen-wan-1.3b/algo_config.yaml") == "mimicgen-wan-1.3b"
    assert name("vera-ckpts/wan-droid-14b/algo_config.yaml") == "wan-droid-14b"
    assert name("/tmp/tmpab12.yaml", model={"tuned_ckpt_path": "/m/export_a/model.ckpt"}) == "export_a"
    assert name("/tmp/tmpab12.yaml", model={"tuned_ckpt_path": "/m/export_b.ckpt"}) == "export_b"
    assert name("/tmp/tmpab12.yaml") == "tmpab12"


# ---------------------------------------------------------------------------
# Allegro
# ---------------------------------------------------------------------------
def _allegro(planner, idm, **policy):
    return {
        "type": "MotionPolicyAllegroCfg",
        "name": "motion_policy_allegro",
        "motion_planner": {
            "type": "PlannerCfg",
            "algorithm_config_path": "<tmp>/algo_config.yaml",
            "flow_planner_data_root": "<tmp>/fp",
            **planner,
        },
        "dynamics_model": idm,
        "controller": _WAN_CONTROLLER,
        **policy,
    }


_ALLEGRO_VIEWS = ["camera_0", "camera_1", "camera_2"]


def test_allegro_builder_defaults(builder, tmp_path):
    mod = builder("allegro", "MotionPolicyAllegro")
    policy = mod.build_policy(
        _CPU, algo_config_path=_algo_config(tmp_path, context=17, sample_steps=20),
        flow_planner_data_root=str(tmp_path / "fp"), dynamics_run_id="run0",
    )
    assert _snapshot(policy, tmp_path) == _allegro(
        {"diffusion_sampling_timesteps": 20, "alltracker_temporal_stride": 4},
        _wandb_idm("run0"),
        motion_plan_scale=3.0, context_frames=17, control_view_keys=_ALLEGRO_VIEWS,
    )


def test_allegro_builder_with_local_idm(builder, tmp_path):
    mod = builder("allegro", "MotionPolicyAllegro", local_idm=True)
    algo = _algo_config(tmp_path)
    policy = mod.build_policy(_CPU, algo_config_path=algo, dynamics_run_id="ignored")
    snapshot = _snapshot(policy, tmp_path)
    assert snapshot["dynamics_model"] == _LOCAL_IDM
    assert snapshot["motion_planner"]["flow_planner_data_root"] == "<tmp>"
    assert snapshot["control_view_keys"] == _ALLEGRO_VIEWS


def test_allegro_builder_has_no_default_planner_or_idm(builder, tmp_path):
    mod = builder("allegro", "MotionPolicyAllegro")
    assert mod.DEFAULT_DYNAMICS_RUN_ID is None and mod.DEFAULT_DYNAMICS_CKPT is None
    assert not hasattr(mod, "DEFAULT_WAN_ALGO_CONFIG_PATH")
    with pytest.raises(ValueError, match="--algo-config"):
        mod.build_policy(_CPU, dynamics_run_id="run0")
    with pytest.raises(FileNotFoundError, match="VERA_ALLEGRO_DYNAMICS_CKPT"):
        mod.build_policy(_CPU, algo_config_path=_algo_config(tmp_path))
    mod = builder("allegro", "MotionPolicyAllegro", local_idm=False)
    with pytest.raises(FileNotFoundError, match="--dynamics-run-id"):
        mod.build_policy(_CPU, algo_config_path=_algo_config(tmp_path))


def test_allegro_builder_overrides(builder, tmp_path, monkeypatch):
    mod = builder("allegro", "MotionPolicyAllegro")
    monkeypatch.setenv("VERA_ALLEGRO_CONTROL_VIEWS", "camera_0, camera_2")
    policy = mod.build_policy(
        _CPU, algo_config_path=_algo_config(tmp_path), flow_planner_data_root=str(tmp_path / "fp"),
        control_view_keys=["camera_5"], n_action_steps=4, alltracker_temporal_stride=0,
        motion_plan_scale=2.0, dynamics_run_id="run3",
    )
    assert _snapshot(policy, tmp_path) == _allegro(
        {"diffusion_sampling_timesteps": 40}, _wandb_idm("run3"),
        motion_plan_scale=2.0, n_action_steps=4, context_frames=9, control_view_keys=["camera_0", "camera_2"],
    )


# ---------------------------------------------------------------------------
# default config paths
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "embodiment,policy_attr",
    [("mimicgen", "MotionPolicyGripper"), ("droid", "MotionPolicyDroidNative")],
)
def test_wan_builders_use_the_module_default_paths(builder, tmp_path, monkeypatch, embodiment, policy_attr):
    mod = builder(embodiment, policy_attr, local_idm=True)
    algo = _algo_config(tmp_path)
    monkeypatch.setattr(mod, "DEFAULT_WAN_ALGO_CONFIG_PATH", algo)
    planner = mod.build_policy(_CPU).cfg.motion_planner
    assert planner.algorithm_config_path == algo
    assert planner.flow_planner_data_root == str(tmp_path)


@pytest.mark.parametrize(
    "embodiment,folder",
    [("mimicgen", "mimicgen-wan-1.3b"), ("droid", "wan-droid-14b")],
)
def test_wan_builders_default_to_the_hosted_planner_folders(embodiment, folder):
    from vera.utils.paths import repository_root

    mod = importlib.import_module(f"vera.server.start_server_{embodiment}")
    expected = repository_root() / "vera-ckpts" / folder / "algo_config.yaml"
    assert Path(mod.DEFAULT_WAN_ALGO_CONFIG_PATH) == expected


@pytest.mark.parametrize(
    "embodiment,policy_attr,env_var",
    [
        ("mimicgen", "MotionPolicyGripper", "VERA_MIMICGEN_DYNAMICS_CKPT"),
        ("droid", "MotionPolicyDroidNative", "VERA_DROID_DYNAMICS_CKPT"),
    ],
)
def test_wan_builders_use_wandb_only_for_a_named_run(builder, tmp_path, embodiment, policy_attr, env_var):
    mod = builder(embodiment, policy_attr, local_idm=False)
    assert mod.DEFAULT_DYNAMICS_RUN_ID is None
    with pytest.raises(FileNotFoundError, match=env_var):
        mod.build_policy(_CPU, algo_config_path=_algo_config(tmp_path))


# ---------------------------------------------------------------------------
# relative planner paths, IDM label, debug dumps
# ---------------------------------------------------------------------------
def test_relative_planner_paths_resolve_against_the_config_folder(tmp_path, monkeypatch):
    from omegaconf import OmegaConf

    from vera.policy.motion_policy_loading import _resolve_flow_planner_paths

    root, cwd = tmp_path / "planner", tmp_path / "cwd"
    (root / "sub").mkdir(parents=True)
    (cwd / "here").mkdir(parents=True)
    (root / "sub" / "video_model.ckpt").write_bytes(b"")
    (cwd / "here" / "flow_decoder.ckpt").write_bytes(b"")
    monkeypatch.chdir(cwd)
    cfg = OmegaConf.create({"algorithm": {
        "model": {"tuned_ckpt_path": "sub/video_model.ckpt", "ckpt_path": "/abs/base"},
        "flow_decoder": {"ckpt_path": "here/flow_decoder.ckpt"},
        "vae": {"ckpt_path": "missing/vae.pth"},
        "clip": {"ckpt_path": ""},
    }})
    _resolve_flow_planner_paths(cfg, root)
    assert cfg.algorithm.model.tuned_ckpt_path == str((root / "sub" / "video_model.ckpt").resolve())
    assert cfg.algorithm.model.ckpt_path == "/abs/base"
    assert cfg.algorithm.flow_decoder.ckpt_path == str((cwd / "here" / "flow_decoder.ckpt").resolve())
    assert cfg.algorithm.vae.ckpt_path == str((root / "missing" / "vae.pth").resolve())
    assert cfg.algorithm.clip.ckpt_path == ""


def test_idm_label_names_the_checkpoint_that_was_resolved(tmp_path):
    from vera.policy.motion_policy_types import DynamicsCfg, ModelCheckpoint
    from vera.server.protocol.adapter_factory import _idm_label

    assert _idm_label(DynamicsCfg(ckpt_path=str(tmp_path / "pusht-idm" / "model.ckpt"))) == "pusht-idm"
    assert _idm_label(DynamicsCfg(ckpt=ModelCheckpoint(entity="e", project="p", run_id="run4"))) == "run4"
    assert _idm_label(None) == ""


def test_debug_dump_dir_precedence(monkeypatch):
    from vera.server.start_vera_server import DEFAULT_DROID_DEBUG_DUMP_DIR, _debug_dump_dir

    monkeypatch.delenv("VERA_DEBUG_DUMP_DIR", raising=False)
    assert not os.path.isabs(DEFAULT_DROID_DEBUG_DUMP_DIR)
    assert _debug_dump_dir("droid", None, False) == DEFAULT_DROID_DEBUG_DUMP_DIR
    assert _debug_dump_dir("mimicgen", None, False) is None
    assert _debug_dump_dir("droid", "flag_dir", False) == "flag_dir"
    assert _debug_dump_dir("droid", "flag_dir", True) is None
    monkeypatch.setenv("VERA_DEBUG_DUMP_DIR", "env_dir")
    assert _debug_dump_dir("mimicgen", None, False) == "env_dir"
    assert _debug_dump_dir("droid", "flag_dir", False) == "flag_dir"


def test_debug_dumps_need_a_folder():
    from types import SimpleNamespace

    from vera.policy.diagnostics import MotionPolicyDiagnosticsMixin
    from vera.policy.motion_policy_types import MotionPolicyCfg

    assert next(f for f in dataclasses.fields(MotionPolicyCfg) if f.name == "debug_dump_dir").default is None

    class _Policy(MotionPolicyDiagnosticsMixin):
        def __init__(self):
            self.cfg = SimpleNamespace(debug_dump_enabled=True, debug_dump_dir=None)
            self.logged = []
            self._reset_debug_dump_run_state()

        def _log(self, msg):
            self.logged.append(msg)

    policy = _Policy()
    assert policy._ensure_debug_dump_run_dir() is None
    assert policy._ensure_debug_dump_run_dir() is None
    assert len(policy.logged) == 1
