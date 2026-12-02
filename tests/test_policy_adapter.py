"""Unit tests for VeraPolicyAdapter — exercises the translation + state hygiene with a fake
policy (no model load). Proves: obs translation, (H,D) action shape, session auto-reset,
cold-start flag, reset clears first-infer, collapse canary, uint8->float normalization."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from vera.server.protocol.vera_policy_adapter import VeraPolicyAdapter

from tests.helpers import FakePolicy, adapter_config, adapter_obs


def test_infer_returns_H_by_D_action():
    a = VeraPolicyAdapter(FakePolicy(H=10, D=8), adapter_config())
    out = a.infer(adapter_obs())
    assert out["action"].shape == (10, 8)               # (B,H,D) squeezed to (H,D)
    assert out["info"]["chunk_len"] == 10
    assert a._policy.last_mode == "replace"


def test_uint8_context_normalized_and_passed():
    fp = FakePolicy()
    a = VeraPolicyAdapter(fp, adapter_config())
    a.infer(adapter_obs(uint8=True))
    assert fp.last_context_shape == (9, 128, 192, 3)    # context forwarded as [T,H,W,3]


def test_cold_start_only_on_first_infer():
    a = VeraPolicyAdapter(FakePolicy(), adapter_config())
    assert a.infer(adapter_obs())["info"]["cold_start"] is True
    assert a.infer(adapter_obs())["info"]["cold_start"] is False


def test_reset_restores_cold_start_and_calls_policy():
    fp = FakePolicy()
    a = VeraPolicyAdapter(fp, adapter_config())
    a.infer(adapter_obs())
    a.reset({"session_id": "s1", "reason": "test"})
    assert fp.reset_calls == 1
    assert a.infer(adapter_obs())["info"]["cold_start"] is True


def test_session_change_auto_resets():
    fp = FakePolicy()
    a = VeraPolicyAdapter(fp, adapter_config(needs_session_id=True))
    a.infer(adapter_obs(session_id="ep1"))
    assert fp.reset_calls == 1                            # first session id -> reset
    a.infer(adapter_obs(session_id="ep1"))
    assert fp.reset_calls == 1                            # same session -> no reset
    a.infer(adapter_obs(session_id="ep2"))
    assert fp.reset_calls == 2                            # changed session -> auto reset


def test_execute_horizon_override():
    fp = FakePolicy(H=10)
    a = VeraPolicyAdapter(fp, adapter_config())
    out = a.infer(adapter_obs(execute_horizon=4))
    assert out["action"].shape == (4, 8)
    assert fp.last_execute_horizon == 4


def test_collapse_canary_logs(caplog):
    a = VeraPolicyAdapter(FakePolicy(absmean=1e-5), adapter_config())  # below 1e-3 threshold
    with caplog.at_level("WARNING", logger="vera.adapter"):
        out = a.infer(adapter_obs())
    assert out["info"]["action_absmean"] < 1e-3
    assert any("collapse-canary" in r.message for r in caplog.records)


def test_missing_context_raises():
    a = VeraPolicyAdapter(FakePolicy(), adapter_config())
    with pytest.raises(KeyError):
        a.infer({"q_robot": np.zeros(7)})                # no context_rgb


def test_requires_chunk_capable_policy():
    class NoChunk:
        def reset(self): ...
    with pytest.raises(TypeError):
        VeraPolicyAdapter(NoChunk(), adapter_config())


def test_info_is_msgpack_safe_drops_tensors():
    """Real policies return torch Tensors (vis/flow) in out.info; the wire codec can't serialize
    them. The adapter must keep only msgpack-safe scalars so the response packs cleanly."""
    import torch
    from vera.server.protocol import _msgpack_numpy as mp

    class TensorInfoPolicy(FakePolicy):
        def predict_action_chunk(self, obs, *, context_rgb=None, execute_horizon=None,
                                 context_update_mode="replace"):
            out = super().predict_action_chunk(
                obs, context_rgb=context_rgb, execute_horizon=execute_horizon,
                context_update_mode=context_update_mode)
            out.info = {"vis": torch.zeros(2, 3, 8, 8), "flow": torch.ones(2, 2, 8, 8),
                        "chunk_story_index": 3, "note": "ok"}   # tensors + scalars mixed
            return out

    a = VeraPolicyAdapter(TensorInfoPolicy(), adapter_config())
    out = a.infer(adapter_obs())
    assert "vis" not in out["info"] and "flow" not in out["info"]   # tensors dropped
    assert out["info"]["chunk_story_index"] == 3 and out["info"]["note"] == "ok"  # scalars kept
    mp.packb(out)                                                   # must not raise
