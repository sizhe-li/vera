"""Hot-swap (reload) tests: client-driven switch of embodiment / WAN / IDM ckpt without restarting
the server. Uses a FakePolicy + a reload_fn that rebuilds a fake adapter for the requested params."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from vera.server.protocol.server_config import VeraServerConfig
from vera.server.protocol.vera_policy_adapter import VeraPolicyAdapter
from vera.server.protocol.websocket_policy_server import WebsocketPolicyServer
from vera.server.protocol.websocket_policy_client import WebsocketClientPolicy
from vera.controller.controller import VeraController
from tests.helpers import FakePolicy, SynthBackend

_PORT = 8783

# fake "model registry": embodiment -> (views, action_dim)
_SPECS = {
    "droid":   (["varied_1", "varied_2", "hand"], 7),
    "allegro": (["camera_0", "camera_1", "camera_2"], 16),
}


def _adapter_for(embodiment, dynamics_run_id="default"):
    views, dim = _SPECS[embodiment]
    cfg = VeraServerConfig(
        image_resolution=None, view_keys=views, view_widths=[], proprio_keys=["q_robot"],
        needs_prompt=False, action_horizon=10, action_dim=dim, control_dt=0.001,
        embodiment=embodiment, planner_model=f"{embodiment}-wan", idm_model=str(dynamics_run_id),
        actions_already_metric=True, needs_session_id=True,
    )
    return VeraPolicyAdapter(FakePolicy(H=10, D=dim), cfg)


def _reload_fn(params, old_policy):
    emb = params.get("embodiment", "droid")
    ad = _adapter_for(emb, params.get("dynamics_run_id", "default"))
    return ad, ad.config


@pytest.fixture(scope="module")
def client():
    adapter = _adapter_for("droid")
    srv = WebsocketPolicyServer(adapter, adapter.config, host="127.0.0.1", port=_PORT, reload_fn=_reload_fn)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.8)
    c = WebsocketClientPolicy(host="127.0.0.1", port=_PORT)
    yield c
    c.close()


def _obs(views, T=9):
    ctx = (np.arange(T * 8 * 8 * 3).reshape(T, 8, 8, 3) % 255).astype(np.uint8)
    return {"context_rgb": ctx, "q_robot": np.zeros(7, np.float32), "session_id": "s"}


def test_reload_swaps_embodiment_over_wire(client):
    assert client.get_server_metadata()["embodiment"] == "droid"
    assert client.get_server_metadata()["action_dim"] == 7
    new = client.reload({"embodiment": "allegro"})
    assert new["embodiment"] == "allegro"
    assert new["action_dim"] == 16
    assert len(new["view_keys"]) == 3
    # infer works after the swap, with the new action dim
    out = client.infer(_obs(new["view_keys"]))
    assert np.asarray(out["action"]).shape == (10, 16)
    client.reload({"embodiment": "droid"})            # swap back for other tests


def test_reload_swaps_idm_ckpt(client):
    client.reload({"embodiment": "droid", "dynamics_run_id": "ckptA"})
    assert client.get_server_metadata()["idm_model"] == "ckptA"
    client.reload({"embodiment": "droid", "dynamics_run_id": "ckptB"})
    assert client.get_server_metadata()["idm_model"] == "ckptB"


def test_controller_switch_same_embodiment(client):
    client.reload({"embodiment": "droid", "dynamics_run_id": "ckptA"})
    backend = SynthBackend(_SPECS["droid"][0], n_steps=3)
    ctrl = VeraController(client, backend, action_horizon=10, image_hw=(64, 64))
    assert ctrl.config.idm_model == "ckptA"
    ctrl.switch(embodiment="droid", dynamics_run_id="ckptB")    # ckpt swap, same views
    assert ctrl.config.idm_model == "ckptB"
    assert ctrl.obs_builder.view_keys == _SPECS["droid"][0]     # obs_builder rebuilt, backend still valid
    res = ctrl.run_sync(max_steps=2)
    assert res["chunks"] >= 1


def test_reload_not_supported_without_fn():
    """A server built without reload_fn rejects reload with a clear string error."""
    adapter = _adapter_for("droid")
    srv = WebsocketPolicyServer(adapter, adapter.config, host="127.0.0.1", port=_PORT + 1)  # no reload_fn
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.6)
    c = WebsocketClientPolicy(host="127.0.0.1", port=_PORT + 1)
    with pytest.raises(RuntimeError, match="reload not supported"):
        c.reload({"embodiment": "allegro"})
    c.close()
