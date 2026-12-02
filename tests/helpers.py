"""Fakes and a local policy server shared by the server, adapter and evaluation tests."""
from __future__ import annotations

import socket
import threading
import time

import numpy as np

from vera.policy.base_policy import PolicyOutput
from vera.server.protocol.server_config import VeraServerConfig
from vera.server.protocol.websocket_policy_server import WebsocketPolicyServer


class FakePolicy:
    """Minimal stand-in: records calls, returns a deterministic (B,H,D) chunk."""

    def __init__(self, H=10, D=8, absmean=0.5):
        self.H, self.D, self.absmean = H, D, absmean
        self.reset_calls = 0
        self.last_context_shape = None
        self.last_mode = None
        self.last_execute_horizon = None

    def get_wire_metadata(self):
        return {"action_mode": "cartesian_delta", "dim_u": self.D,
                "action_chunk_horizon": self.H, "n_action_steps": self.H,
                "action_abs_scale": [1.0] * self.D, "context_frames": 9}

    def reset(self):
        self.reset_calls += 1

    def predict_action_chunk(self, obs, *, context_rgb=None, execute_horizon=None,
                             context_update_mode="replace"):
        self.last_context_shape = None if context_rgb is None else np.asarray(context_rgb).shape
        self.last_mode = context_update_mode
        self.last_execute_horizon = execute_horizon
        H = int(execute_horizon or self.H)
        action = np.full((1, H, self.D), self.absmean, dtype=np.float32)
        return PolicyOutput(action=action, info={"src": "fake"})


def adapter_config(**over):
    """Server config for a three-view FakePolicy adapter."""
    base = dict(image_resolution=None, view_keys=["a", "b", "c"], view_widths=[],
                proprio_keys=["q_robot"], needs_prompt=False, action_horizon=10, action_dim=8)
    base.update(over)
    return VeraServerConfig(**base)


def adapter_obs(T=9, H=128, W=192, uint8=True, **extra):
    """An infer request with a deterministic (T, H, W, 3) context."""
    rng = np.arange(T * H * W * 3, dtype=np.float32).reshape(T, H, W, 3) % 255
    ctx = rng.astype(np.uint8) if uint8 else rng / 255.0
    return {"context_rgb": ctx, "q_robot": np.zeros(7, np.float32), **extra}


class SynthBackend:
    """RobotBackend with synthetic camera frames and no hardware."""

    def __init__(self, view_keys, hw=(64, 64), n_steps=3):
        self.view_keys = list(view_keys)
        self.h, self.w = hw
        self.n_steps = n_steps
        self._t = 0
        self.applied = []

    def get_state(self):
        st = {k: (np.full((self.h, self.w, 3), self._t * 10 % 255, np.uint8)) for k in self.view_keys}
        st["joint_position"] = np.zeros(7, np.float32)
        st["cartesian_position"] = np.zeros(6, np.float32)
        st["gripper_position"] = np.zeros(1, np.float32)
        st["_done"] = self._t >= self.n_steps - 1
        return st

    def apply_action(self, action, action_space):
        self.applied.append(np.asarray(action).copy())
        self._t = min(self._t + 1, self.n_steps)

    def reset(self):
        self._t = 0
        self.applied = []


def serve_in_thread(policy, config, port=None):
    """Serve ``policy`` on 127.0.0.1 from a daemon thread and return ``host:port``.

    Without ``port`` a free port is picked.
    """
    if port is None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
    threading.Thread(
        target=lambda: WebsocketPolicyServer(policy, config, host="127.0.0.1", port=port).serve_forever(),
        daemon=True,
    ).start()
    time.sleep(1.0)
    return f"127.0.0.1:{port}"
