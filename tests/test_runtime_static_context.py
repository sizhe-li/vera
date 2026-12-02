"""The adapter's static-context annealer: off by default, and when on it sets hist_guidance
to 0 while the context is nearly static and restores the planner's value afterwards."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vera.server.protocol.vera_policy_adapter import VeraPolicyAdapter
from tests.helpers import FakePolicy, adapter_config


class GuidedPolicy(FakePolicy):
    def __init__(self):
        super().__init__()
        self.motion_planner = SimpleNamespace(hist_guidance=2.5)
        self.configured = []

    def configure_runtime(self, **kwargs):
        self.configured.append(kwargs)
        self.motion_planner.hist_guidance = kwargs.get("hist_guidance", 2.5)
        return kwargs


def _context(moving, batched=False):
    T, H, W = 9, 8, 8
    frames = np.full((T, H, W, 3), 100, dtype=np.uint8)
    if moving:
        frames += (np.arange(T, dtype=np.uint8) * 10)[:, None, None, None]
    return frames[None] if batched else frames


@pytest.mark.parametrize("batched", [False, True])
def test_static_context_anneals_hist_guidance(batched):
    policy = GuidedPolicy()
    adapter = VeraPolicyAdapter(policy, adapter_config(), static_context_anneal=True)
    adapter.infer({"context_rgb": _context(moving=False, batched=batched)})
    adapter.infer({"context_rgb": _context(moving=False, batched=batched)})
    adapter.infer({"context_rgb": _context(moving=True, batched=batched)})
    assert policy.configured == [{"hist_guidance": 0.0}, {"hist_guidance": 2.5}]


def test_annealer_is_off_by_default_and_yields_to_requests():
    policy = GuidedPolicy()
    VeraPolicyAdapter(policy, adapter_config()).infer({"context_rgb": _context(moving=False)})
    assert policy.configured == []

    adapter = VeraPolicyAdapter(policy, adapter_config(), static_context_anneal=True)
    adapter.infer({"context_rgb": _context(moving=False), "hist_guidance": 1.0})
    assert policy.configured == [{"hist_guidance": 1.0}]
