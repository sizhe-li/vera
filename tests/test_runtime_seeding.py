"""Seeding of the server's random generators through the reset message."""
from __future__ import annotations

import random
import threading
import time

import numpy as np
import torch

from vera.server.protocol.vera_policy_adapter import VeraPolicyAdapter
from vera.server.protocol.websocket_policy_client import WebsocketClientPolicy
from vera.server.protocol.websocket_policy_server import WebsocketPolicyServer
from tests.helpers import FakePolicy, adapter_config, adapter_obs

_PORT = 8793


def _draws():
    return random.random(), float(np.random.rand()), torch.rand(3).tolist()


def _draws_after_reset(adapter, **reset_info):
    adapter.reset({"session_id": "s", "reason": "test", **reset_info})
    return _draws()


def test_same_seed_gives_same_draws():
    adapter = VeraPolicyAdapter(FakePolicy(), adapter_config())
    first = _draws_after_reset(adapter, sampler_seed=1007)
    _draws()
    assert _draws_after_reset(adapter, sampler_seed=1007) == first
    assert _draws_after_reset(adapter, sampler_seed=np.int64(1007)) == first
    assert _draws_after_reset(adapter, sampler_seed=1008) != first


def test_seed_is_reported_with_each_chunk():
    adapter = VeraPolicyAdapter(FakePolicy(), adapter_config())
    adapter.reset({"session_id": "s", "sampler_seed": 2001})
    assert adapter.infer(adapter_obs(session_id="s"))["info"]["sampler_seed"] == 2001
    adapter.reset({"session_id": "s"})
    assert adapter.infer(adapter_obs(session_id="s"))["info"]["sampler_seed"] is None


class NoisyPolicy(FakePolicy):
    """Returns actions drawn from the global torch generator, like a sampling planner."""

    def predict_action_chunk(self, obs, *, context_rgb=None, execute_horizon=None,
                             context_update_mode="replace"):
        out = super().predict_action_chunk(obs, context_rgb=context_rgb,
                                           execute_horizon=execute_horizon,
                                           context_update_mode=context_update_mode)
        out.action = torch.rand(out.action.shape).numpy()
        return out


def test_seeded_resets_over_the_wire_repeat_the_samples():
    adapter = VeraPolicyAdapter(NoisyPolicy(), adapter_config())
    server = WebsocketPolicyServer(adapter, adapter.config, host="127.0.0.1", port=_PORT)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.8)
    client = WebsocketClientPolicy(host="127.0.0.1", port=_PORT)

    def episode(seed):
        client.reset({"session_id": "s", "reason": "test", "sampler_seed": seed})
        return np.asarray(client.infer(adapter_obs(session_id="s"))["action"])

    first = episode(7)
    try:
        assert np.array_equal(episode(7), first)
        assert not np.array_equal(episode(8), first)
    finally:
        client.close()
