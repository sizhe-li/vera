"""Server handshake metadata: what the policy loaded, the tracker its planner built, and
settings that configure calls change."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from vera.policy.motion_policy_types import ControllerCfg, DynamicsCfg, ModelCheckpoint, PlannerCfg
from vera.server.protocol.adapter_factory import _EMBODIMENTS, _build_server_config
from vera.server.protocol.vera_policy_adapter import VeraPolicyAdapter
from vera.server.protocol.websocket_policy_client import WebsocketClientPolicy
from vera.server.protocol.websocket_policy_server import WebsocketPolicyServer
from tests.helpers import FakePolicy, adapter_config, adapter_obs

_PORT = 8791


class _TrackingPlanner:
    def motion_tracker_backend(self):
        return "cotracker"


def _policy(planner, **planner_fields):
    policy = FakePolicy(H=8, D=7)
    policy.motion_planner = planner
    policy.cfg = SimpleNamespace(
        motion_planner=PlannerCfg(diffusion_sampling_timesteps=40, **planner_fields),
        dynamics_model=DynamicsCfg(ckpt=ModelCheckpoint(entity="e", project="p", run_id="r1")),
        n_action_steps=8,
    )
    return policy


def _server_config(policy):
    return _build_server_config(
        policy, _EMBODIMENTS["mimicgen"], embodiment="mimicgen", planner_model="",
        idm_model="r1", needs_prompt=False, run_dir="", action_horizon=8,
    )


def test_metadata_names_loaded_models_and_built_tracker():
    policy = _policy(_TrackingPlanner(), algorithm_config_path="/ckpts/wan/algo_config.yaml")
    cfg = _server_config(policy)
    assert cfg.planner == cfg.planner_model == "/ckpts/wan/algo_config.yaml"
    assert cfg.idm == "e/p/r1"
    assert cfg.tracker_built == "cotracker"
    assert (cfg.sample_steps, cfg.n_action_steps, cfg.teacache) == (40, 8, None)


def test_allegro_server_advertises_the_views_its_policy_controls():
    from vera.server.start_server_allegro import ALLEGRO_VIEW_KEYS

    assert _EMBODIMENTS["allegro"].view_keys == ALLEGRO_VIEW_KEYS == ["camera_0", "camera_1", "camera_2"]


def test_example_client_defaults_to_the_documented_droid_port():
    from vera.server import example_client

    assert example_client.build_parser().parse_args([]).port == 8800


def test_metadata_tracker_is_none_for_planners_without_one(tmp_path):
    ckpt = tmp_path / "pusht-dfot" / "model.ckpt"
    cfg = _server_config(_policy(object(), ckpt_path=str(ckpt)))
    assert cfg.planner == cfg.planner_model == str(ckpt.resolve())
    assert cfg.tracker_built is None


def test_metadata_reports_the_builder_settings_that_change_actions():
    planner = _TrackingPlanner()
    planner.lang_guidance, planner.hist_guidance = 2.0, 1.5
    policy = _policy(planner)
    policy.cfg.motion_plan_scale, policy.cfg.action_chunk_horizon = 30.0, 3
    policy.cfg.control_view_keys = ["agentview_image"]
    policy.cfg.controller = ControllerCfg(lam=5.0, action_scale=8.0, clip_du=10000.0, smoothing=0.0,
                                          weight_flow_thresh=0.0)
    cfg = _server_config(policy)
    assert (cfg.motion_plan_scale, cfg.action_chunk_horizon, cfg.control_view_keys) == (30.0, 3, ["agentview_image"])
    assert (cfg.lam, cfg.action_scale, cfg.clip_du, cfg.smoothing, cfg.weight_flow_thresh) == (5.0, 8.0, 10000.0, 0.0, 0.0)
    assert (cfg.lang_guidance, cfg.hist_guidance) == (2.0, 1.5)
    bare = _server_config(_policy(object()))
    assert (bare.lam, bare.motion_plan_scale, bare.lang_guidance) == (None, None, None)


class _ConfigurablePolicy(FakePolicy):
    def configure_runtime(self, **kwargs):
        applied = {"n_action_steps": int(kwargs.get("n_action_steps", 8)),
                   "sample_steps": int(kwargs.get("sample_steps", 40)),
                   "motion_plan_scale": float(kwargs.get("motion_plan_scale", 1.0)),
                   "lang_guidance": float(kwargs.get("lang_guidance", 0.0))}
        if "tracker_backend" in kwargs:
            applied["tracker"] = {"tracker_built": kwargs["tracker_backend"]}
        return applied


def test_configure_changes_reach_later_handshakes():
    adapter = VeraPolicyAdapter(_ConfigurablePolicy(H=8, D=7),
                                adapter_config(action_horizon=8, n_action_steps=8, sample_steps=40))
    server = WebsocketPolicyServer(adapter, adapter.config, host="127.0.0.1", port=_PORT)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.8)
    client = WebsocketClientPolicy(host="127.0.0.1", port=_PORT)
    client.configure({"n_action_steps": 4, "sample_steps": 10, "tracker_backend": "megaflow",
                      "motion_plan_scale": 2.5, "lang_guidance": 3.0})
    client.close()
    later = WebsocketClientPolicy(host="127.0.0.1", port=_PORT)
    meta = later.get_server_metadata()
    later.close()
    assert (meta["n_action_steps"], meta["sample_steps"], meta["action_horizon"]) == (4, 10, 4)
    assert meta["tracker_built"] == "megaflow"
    assert meta["motion_plan_scale"] == 2.5
    # the planner of this test has no guidance, so the handshake keeps None
    assert meta["lang_guidance"] is None


def test_request_enabled_adapter_options_are_reported():
    adapter = VeraPolicyAdapter(FakePolicy(), adapter_config())
    adapter.infer(adapter_obs(flow_comp=True, flow_comp_klin=0.01, adaptive_gains=True))
    adapter.reset({})
    assert (adapter.config.flow_comp, adapter.config.adaptive_gains) == (0.01, True)
    adapter.infer(adapter_obs(flow_comp=False))
    assert adapter.config.flow_comp is None
