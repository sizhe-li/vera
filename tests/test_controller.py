"""Controller tests: ObsBuilder cold-start + ActionPlayer denorm (unit) and the full sync/async
control loop against a real FakePolicy server (e2e, hardware-free synthetic backend)."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from vera.server.protocol.server_config import VeraServerConfig
from vera.server.protocol.vera_policy_adapter import VeraPolicyAdapter
from vera.server.protocol.websocket_policy_server import WebsocketPolicyServer
from vera.server.protocol.websocket_policy_client import WebsocketClientPolicy
from vera.controller.obs_builder import ObsBuilder
from vera.controller.action_player import ActionPlayer
from vera.controller.controller import VeraController
from tests.helpers import FakePolicy, SynthBackend

_PORT = 8781
VIEWS = ["v1", "v2", "v3"]


# ---- unit: ObsBuilder cold-start --------------------------------------------- #
def test_obs_builder_cold_start_single_frame():
    ob = ObsBuilder(VIEWS, image_hw=(32, 48), context_frames=9)
    st = {k: np.zeros((64, 64, 3), np.uint8) for k in VIEWS}
    st["joint_position"] = np.zeros(7, np.float32)
    o1 = ob.build(st, session_id="s")
    assert o1["context_rgb"].shape == (1, 32, 48 * 3, 3)        # cold start: T=1, width-concat 3 views
    assert o1["view_widths"] == [48, 48, 48]
    assert "q_robot" in o1 and o1["q_robot"].shape == (7,)
    o2 = ob.build(st, session_id="s")
    assert o2["context_rgb"].shape[0] == 2                       # window grows
    ob.reset()
    assert ob.build(st, session_id="s")["context_rgb"].shape[0] == 1  # reset -> cold start again


# ---- unit: ActionPlayer denorm contract -------------------------------------- #
def _cfg(**over):
    base = dict(image_resolution=None, view_keys=VIEWS, view_widths=[], proprio_keys=["q_robot"],
                needs_prompt=False, action_horizon=10, action_dim=7, control_dt=0.001)
    base.update(over)
    return VeraServerConfig(**base)


def test_action_player_already_metric_passthrough():
    p = ActionPlayer(_cfg(actions_already_metric=True, action_abs_scale=[5.0] * 7, gripper_dim_index=-1))
    a = np.full((4, 7), 0.2, np.float32)
    out = p.denormalize(a)
    # already metric -> NOT scaled by 5.0; gripper dim binarized (0.2 -> 0.0)
    assert np.allclose(out[:, :6], 0.2)
    assert np.allclose(out[:, 6], 0.0)


def test_action_player_scales_when_not_metric():
    p = ActionPlayer(_cfg(actions_already_metric=False, action_abs_scale=[5.0] * 7, gripper_dim_index=-1))
    out = p.denormalize(np.full((2, 7), 0.2, np.float32))
    assert np.allclose(out[:, :6], 1.0)                         # 0.2 * 5.0
    assert np.allclose(out[:, 6], 0.0)                          # gripper 0.2 -> binarize -> 0


# ---- e2e: full control loop against a real FakePolicy server ----------------- #
@pytest.fixture(scope="module")
def server():
    fake = FakePolicy(H=10, D=7, absmean=0.5)
    cfg = _cfg(embodiment="droid", planner_model="fake", idm_model="fake",
               actions_already_metric=True, action_abs_scale=[1.0] * 7, needs_session_id=True)
    adapter = VeraPolicyAdapter(fake, cfg)
    srv = WebsocketPolicyServer(adapter, adapter.config, host="127.0.0.1", port=_PORT)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.8)
    yield


def _make_controller():
    client = WebsocketClientPolicy(host="127.0.0.1", port=_PORT)
    backend = SynthBackend(VIEWS, n_steps=3)
    ctrl = VeraController(client, backend, action_horizon=10, context_frames=9, image_hw=(64, 64))
    return ctrl, backend, client


def test_sync_loop_drives_backend(server):
    ctrl, backend, client = _make_controller()
    res = ctrl.run_sync(prompt="pick up", max_steps=3)
    assert res["chunks"] >= 1
    assert len(backend.applied) == 10 * res["chunks"]          # H=10 actions applied per chunk
    assert np.asarray(backend.applied[0]).shape == (7,)
    client.close()


def test_async_loop_drives_backend(server):
    ctrl, backend, client = _make_controller()
    res = ctrl.run_async(prompt="pick up", max_steps=3)
    assert res["chunks"] >= 1
    assert len(backend.applied) >= 10                          # at least one chunk played
    client.close()


def test_unknown_handshake_keys_are_ignored(caplog):
    """A newer server may send keys this client does not know; the client logs them and connects."""

    class _Client:
        def get_server_metadata(self):
            return {**_cfg().__dict__, "added_later": 1}
    with caplog.at_level("WARNING", logger="vera.controller"):
        ctrl = VeraController(_Client(), SynthBackend(VIEWS), action_horizon=10, image_hw=(64, 64))
    assert ctrl.config.view_keys == VIEWS
    assert any("added_later" in r.message for r in caplog.records)


def test_provenance_drift_warns(caplog, monkeypatch):
    """Client warns when the server's advertised git_head differs from the client's local commit."""
    from vera.controller import controller as controller_module
    from vera.controller.controller import VeraController

    monkeypatch.setattr(controller_module, "_local_git_head", lambda: "0123456789abcdef0123")

    class _Client:
        def get_server_metadata(self):
            d = _cfg(git_head="deadbeefdeadbeefdeadbeef", hostname="gpu-node").__dict__
            return {k: v for k, v in d.items()}
    with caplog.at_level("WARNING", logger="vera.controller"):
        VeraController(_Client(), SynthBackend(VIEWS), action_horizon=10, image_hw=(64, 64))
    assert any("CODE DRIFT" in r.message for r in caplog.records)


# ---- unit: camera reader for the robot backend ------------------------------- #
def test_robot_backend_camera_reader_option(monkeypatch):
    import importlib
    import sys
    import types

    from vera.controller import droid_camera_reader, run_controller

    assert run_controller.load_camera_reader(run_controller.DEFAULT_CAMERA_READER) is (
        droid_camera_reader.camera_reader
    )
    assert importlib.import_module("vera.controller.nora_camera_reader") is droid_camera_reader
    with pytest.raises(ValueError, match="module:function"):
        run_controller.load_camera_reader("vera.controller.droid_camera_reader")

    built = {}

    class _Backend:
        def __init__(self, view_keys, *, camera_reader=None):
            built.update(view_keys=view_keys, camera_reader=camera_reader)

    class _Client:
        def __init__(self, host, port):
            pass

        def get_server_metadata(self):
            return {"view_keys": ["varied_1", "varied_2", "hand"]}

    class _Controller:
        def __init__(self, client, backend, **kwargs):
            pass

        def run_sync(self, prompt, max_steps):
            return {}

    reader = types.ModuleType("_test_camera_reader")
    reader.read = lambda obs: {}
    monkeypatch.setitem(sys.modules, "_test_camera_reader", reader)
    monkeypatch.setattr("vera.controller.robot_iface.RobotEnvBackend", _Backend)
    monkeypatch.setattr("vera.server.protocol.websocket_policy_client.WebsocketClientPolicy", _Client)
    monkeypatch.setattr("vera.controller.controller.VeraController", _Controller)
    monkeypatch.setattr(sys, "argv", ["run_controller", "--backend", "robot",
                                      "--camera-reader", "_test_camera_reader:read"])
    run_controller.main()
    assert built == {"view_keys": ["varied_1", "varied_2", "hand"], "camera_reader": reader.read}


def test_droid_camera_reader_maps_the_three_views():
    from vera.controller import droid_camera_reader as r

    frames = {}
    for i, key in enumerate((r._VARIED_1, r._VARIED_2, r._HAND)):
        bgra = np.zeros((4, 6, 4), np.uint8)
        bgra[..., 0] = 10 * i + 1  # B
        bgra[..., 2] = 10 * i + 3  # R
        frames[key] = bgra
    views = r.camera_reader({"image": frames})
    assert list(views) == ["varied_1", "varied_2", "hand"]
    for i, view in enumerate(views.values()):
        assert view.shape == (4, 6, 3)
        assert view[0, 0].tolist() == [10 * i + 3, 0, 10 * i + 1]
