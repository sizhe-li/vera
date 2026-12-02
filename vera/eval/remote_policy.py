"""RemotePolicy: a BasePolicy whose inference runs on a VERA policy server.

The env runners call ``predict_action`` once per env step. RemotePolicy keeps a local context
window and an action queue and calls the server's chunked ``infer`` only when the queue is
empty, so a large planner is evaluated on the server's GPU without being loaded in the client.
The evaluation clients in ``vera.eval`` (``python -m vera.eval.mimicgen`` and
``python -m vera.eval.pusht``) run the env runners with it.
"""
from __future__ import annotations

import time
import uuid
from collections import deque
from typing import List, Optional

import numpy as np

from vera.policy.base_policy import BasePolicy, PolicyObservation, PolicyOutput


class RemotePolicy(BasePolicy):
    """A BasePolicy whose inference runs on the remote server. Bridges the runner's per-step
    predict_action to the server's chunked infer: accumulate a context window of the runner's
    (already view-concatenated) rgb, call infer when the action queue is empty, pop one per step."""

    cfg = None
    device = None

    def __init__(self, client, *, view_keys: List[str], view_widths: List[int], context_frames: int,
                 prompt: Optional[str] = None, verbose: bool = True):
        self._client = client
        self._view_keys = list(view_keys)
        self._view_widths = list(view_widths)
        self._window: deque = deque(maxlen=int(context_frames))
        self._queue: deque = deque()
        self._session = str(uuid.uuid4())
        self.prompt = prompt   # per-rollout WAN prompt; set/change anytime (no server restart needed)
        # Per-chunk progress feedback (the dream/denoise runs server-side, so the notebook is
        # otherwise silent between chunks). Tail the server log for the live denoise %.
        self._verbose = bool(verbose)
        self._chunk = 0
        self._step = 0

    @staticmethod
    def _to_uint8(rgb) -> np.ndarray:
        a = np.asarray(rgb)
        if a.ndim == 4:
            a = a[0]                       # (1,H,W,3) -> (H,W,3)
        if np.issubdtype(a.dtype, np.floating):
            a = (np.clip(a, 0.0, 1.0) * 255).astype(np.uint8)
        return np.ascontiguousarray(a.astype(np.uint8))

    def reset(self, sampler_seed: Optional[int] = None) -> None:
        """Start a new episode. With ``sampler_seed`` the server seeds its sampler for the episode."""
        self._window.clear()
        self._queue.clear()
        self._session = str(uuid.uuid4())
        self._chunk = 0
        self._step = 0
        reset_info = {"session_id": self._session, "reason": "eval_episode"}
        if sampler_seed is not None:
            reset_info["sampler_seed"] = int(sampler_seed)
        self._client.reset(reset_info)

    def warmup_obs(self, obs: PolicyObservation) -> None:
        self._window.append(self._to_uint8(obs.rgb))      # fill context, no inference

    def predict_action(self, obs: PolicyObservation) -> PolicyOutput:
        self._step += 1
        self._window.append(self._to_uint8(obs.rgb))
        if not self._queue:
            context_rgb = np.stack(list(self._window), axis=0)     # (T,H,W,3) uint8
            req = {
                "context_rgb": context_rgb,
                "view_keys": list(obs.view_keys or self._view_keys),
                "view_widths": list(obs.view_widths or self._view_widths),
                "session_id": self._session,
            }
            if self.prompt is not None:
                req["prompt"] = self.prompt
            if self._verbose:
                # Starts the line; the server is now denoising (watch the live denoise % in the
                # server log / the viewer at :vis-port). Completed in-place once the chunk returns.
                print(f"    chunk {self._chunk + 1:>3} (env step {self._step:>3}): dreaming "
                      f"+ denoising on server…", end="", flush=True)
            _t0 = time.time()
            out = self._client.infer(req)
            actions = np.asarray(out["action"], dtype=np.float32)
            for row in actions:
                self._queue.append(row)
            self._chunk += 1
            if self._verbose:
                print(f"\r    chunk {self._chunk:>3} (env step {self._step:>3}): dream done in "
                      f"{time.time() - _t0:4.1f}s → committing {len(actions)} actions "
                      f"(|a|={np.abs(actions).mean():.3f})            ", flush=True)
        action = self._queue.popleft()
        return PolicyOutput(action=action[None, :], info=None)     # (1, D) for the env step

    def get_warm_start_state(self):
        return None

    def set_warm_start_state(self, state) -> None:
        del state

