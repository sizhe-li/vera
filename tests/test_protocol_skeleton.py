"""End-to-end smoke test for the model-agnostic transport skeleton.

Dummy echo policy (no checkpoints): start the real WebsocketPolicyServer in a thread,
connect the real WebsocketClientPolicy, and check the handshake + infer round-trip
(incl. numpy arrays) + reset + the string-error sentinel. Proves the transport works
before any vera model is wired in.
"""
import numpy as np

from vera.server.protocol import (
    BasePolicy,
    VeraServerConfig,
    WebsocketClientPolicy,
)

from tests.helpers import serve_in_thread

PORT = 8771


class EchoPolicy(BasePolicy):
    """Returns a (H, D) action chunk derived from the obs, tracks reset calls."""
    def __init__(self, H=10, D=8):
        self.H, self.D = H, D
        self.reset_count = 0
        self.last_session = None

    def infer(self, obs):
        # echo back the mean of the rgb so we can verify numpy made the round trip
        rgb = obs["rgb"]
        chunk = np.full((self.H, self.D), float(rgb.mean()), dtype=np.float32)
        return {"action": chunk, "server_timing": {"total_s": 0.001},
                "echo_session": obs.get("session_id", "")}

    def reset(self, reset_info):
        self.reset_count += 1
        self.last_session = reset_info.get("session_id")


def test_transport_roundtrip():
    policy = EchoPolicy()
    cfg = VeraServerConfig(
        image_resolution=(128, 192), view_keys=["ext1", "ext2", "wrist"],
        view_widths=[192, 192, 192], proprio_keys=["q_robot", "gripper_qpos"],
        needs_prompt=True, action_horizon=10, action_dim=8, embodiment="droid",
        planner_model="dummy_echo", idm_model="dummy_echo",
    )
    serve_in_thread(policy, cfg, port=PORT)

    client = WebsocketClientPolicy(host="127.0.0.1", port=PORT)

    # 1. handshake: client got the server config
    md = client.get_server_metadata()
    assert md["action_horizon"] == 10
    assert md["view_keys"] == ["ext1", "ext2", "wrist"]
    assert md["embodiment"] == "droid"

    # 2. infer round-trip with a numpy obs
    rgb = (np.ones((128, 576, 3), dtype=np.uint8) * 7)
    out = client.infer({"rgb": rgb, "session_id": "ep0", "prompt": "pick up the cube"})
    chunk = out["action"]
    assert chunk.shape == (10, 8) and chunk.dtype == np.float32
    assert np.allclose(chunk, 7.0)            # mean of all-7 rgb survived the wire
    assert out["echo_session"] == "ep0"

    # 3. reset
    client.reset({"session_id": "ep1"})
    assert policy.reset_count == 1 and policy.last_session == "ep1"

    client.close()


def test_error_sentinel():
    """A policy exception must come back as a string and make the client raise."""
    class BoomPolicy(BasePolicy):
        def infer(self, obs):
            raise ValueError("boom")
        def reset(self, info):
            pass

    cfg = VeraServerConfig(
        image_resolution=None, view_keys=["v"], view_widths=[1],
        proprio_keys=[], needs_prompt=False,
    )
    port = PORT + 1
    serve_in_thread(BoomPolicy(), cfg, port=port)
    client = WebsocketClientPolicy(host="127.0.0.1", port=port)
    raised = False
    try:
        client.infer({"rgb": np.zeros((1, 1, 3), np.uint8)})
    except RuntimeError as e:
        raised = True
        assert "boom" in str(e)
    assert raised, "client should raise on a string (error) response"
