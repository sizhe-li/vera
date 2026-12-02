"""Thin websocket transport that serves a BasePolicy.

Adapted from DreamZero's eval_utils/policy_server.py (roboarena transport): the same
metadata-on-connect handshake, endpoint-multiplexed infer/reset and string-response error
sentinel. It adds a SIGTERM/SIGINT/atexit flush so killing the server mid-episode does not
lose data, and configure (live tuning), observe and reload (model hot-swap) endpoints. State
stays in the policy; this layer is stateless.
"""
from __future__ import annotations

import asyncio
import atexit
import dataclasses
import logging
import signal
import traceback

import websockets.asyncio.server
import websockets.frames

from .base_policy import BasePolicy
from .server_config import VeraServerConfig
from . import _msgpack_numpy as msgpack_numpy

logger = logging.getLogger("vera.server")


class WebsocketPolicyServer:
    def __init__(
        self,
        policy: BasePolicy,
        config: VeraServerConfig,
        host: str = "0.0.0.0",
        port: int = 8000,
        reload_fn=None,
    ) -> None:
        self._policy = policy
        self._config = config
        self._host = host
        self._port = port
        # reload_fn(params: dict, old_policy) -> (new_policy, new_config). When provided, a client
        # can hot-swap the model (embodiment / WAN / IDM ckpt) at runtime without restarting the
        # process. Responsible for freeing the old model's GPU memory before building the new one.
        self._reload_fn = reload_fn
        # Last-applied configure kwargs, accumulated across configure calls. Replayed
        # onto the new policy after a reload so a planner/IDM hot-swap does NOT silently
        # revert operator tuning (guidance, gripper gate, debug-dump re-enable, ...).
        self._applied_config: dict = {}
        self._install_flush_handlers()

    # --- lifecycle: flush on kill -----------------------------------------------
    def _flush(self, *_a):
        flush = getattr(self._policy, "flush", None)
        if callable(flush):
            try:
                flush()
                logger.info("policy.flush() ran on shutdown")
            except Exception:
                logger.exception("policy.flush() failed on shutdown")

    def _install_flush_handlers(self):
        atexit.register(self._flush)
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, lambda *_: (self._flush(), exit(0)))
            except (ValueError, OSError):
                pass  # not main thread / not supported

    # --- runtime config sync ----------------------------------------------------
    def _sync_action_horizon(self, applied, requested=None) -> None:
        # chunk-commit size must move with n_action_steps or the policy and adapter disagree.
        n = None
        if isinstance(applied, dict) and applied.get("n_action_steps") is not None:
            n = int(applied["n_action_steps"])
        elif requested is not None:
            n = int(requested)
        if n is None:
            return
        cap = 16
        if isinstance(applied, dict) and applied.get("action_chunk_horizon"):
            cap = int(applied["action_chunk_horizon"])
        n = max(1, min(n, cap))
        adapter = self._policy
        if hasattr(adapter, "_default_H"):
            adapter._default_H = n
        # keep the handshake metadata in step so future connects see the live value
        self._config.action_horizon = n
        cfg = getattr(adapter, "config", None)
        if cfg is not None and cfg is not self._config:
            cfg.action_horizon = n
        logger.info("action_horizon -> %d (follows n_action_steps)", n)

    def _sync_reported_settings(self, applied) -> None:
        # configure can change what the handshake reports; later connections must see it
        if not isinstance(applied, dict):
            return
        if applied.get("n_action_steps") is not None:
            self._config.n_action_steps = int(applied["n_action_steps"])
        if applied.get("sample_steps"):
            self._config.sample_steps = int(applied["sample_steps"])
        tracker = applied.get("tracker")
        if isinstance(tracker, dict) and "tracker_built" in tracker:
            self._config.tracker_built = tracker["tracker_built"]
        for key, kind in (("action_chunk_horizon", int), ("context_frames", int), ("motion_plan_scale", float)):
            if applied.get(key) is not None:
                setattr(self._config, key, kind(applied[key]))
        if "control_view_keys" in applied:
            views = applied["control_view_keys"]
            self._config.control_view_keys = None if views is None else list(views)
        # configure reports 0.0 for planners without guidance; those keep None
        for key in ("lang_guidance", "hist_guidance"):
            if applied.get(key) is not None and getattr(self._config, key) is not None:
                setattr(self._config, key, float(applied[key]))

    # --- serve ----------------------------------------------------------------
    def serve_forever(self) -> None:
        logger.info(
            "vera policy server on %s:%d | %s + %s | H=%d dt=%.4f | host=%s git=%s%s",
            self._host, self._port, self._config.planner_model, self._config.idm_model,
            self._config.action_horizon, self._config.control_dt,
            self._config.hostname, self._config.git_head[:8],
            " (dirty)" if self._config.git_dirty else "",
        )
        asyncio.run(self._run())

    async def _run(self):
        async with websockets.asyncio.server.serve(
            self._handler, self._host, self._port,
            compression=None, max_size=None,
            # long ping so slow WAN forward passes don't trip the keepalive
            ping_interval=60, ping_timeout=600,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket):
        logger.info("connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        # handshake: declare the config so the client adapts (no hardcoding)
        await websocket.send(packer.pack(dataclasses.asdict(self._config)))
        while True:
            try:
                msg = msgpack_numpy.unpackb(await websocket.recv())
                endpoint = msg.pop("endpoint", "infer")
                if endpoint == "reset":
                    self._policy.reset(msg)
                    await websocket.send("reset successful")
                elif endpoint == "infer":
                    action = self._policy.infer(msg)
                    await websocket.send(packer.pack(action))
                elif endpoint == "observe":
                    # executed-frame report -> immediate retro-render of the just-played
                    # chunk's executed-vs-dream panel (no inference, no episode state change)
                    if hasattr(self._policy, "observe"):
                        await websocket.send(packer.pack(self._policy.observe(msg)))
                    else:
                        await websocket.send("observe not supported by this policy")
                elif endpoint == "configure":
                    # Live runtime tuning (lang/hist guidance, motion_plan_scale,
                    # gripper gate params, debug dumps, ...): forwards kwargs to the
                    # underlying policy's configure_runtime; returns the applied dict.
                    try:
                        inner = getattr(self._policy, "_policy", self._policy)
                        applied = inner.configure_runtime(**msg)
                        # Remember the operator's intent so a later reload can replay it.
                        # configure_runtime mutates cfg field-by-field (not transactional),
                        # but we only reach here on a full success, so every key in msg took.
                        self._applied_config.update(msg)
                        if "n_action_steps" in msg:
                            self._sync_action_horizon(applied, msg.get("n_action_steps"))
                        self._sync_reported_settings(applied)
                        await websocket.send(packer.pack({"applied": applied}))
                    except Exception as e:  # noqa: BLE001
                        await websocket.send(f"configure failed: {e!r}")
                elif endpoint == "reload":
                    # hot-swap the model (embodiment / WAN / IDM ckpt). Requests are serialized on
                    # the connection, so no infer runs concurrently. The reload_fn frees the old
                    # model before building the new one. Re-advertise the new config so the client
                    # adapts (new views / action_dim / provenance).
                    if self._reload_fn is None:
                        await websocket.send("reload not supported by this server")
                    else:
                        logger.info("reload requested: %s", {k: msg[k] for k in sorted(msg)})
                        new_policy, new_config = self._reload_fn(msg, self._policy)
                        self._policy = new_policy
                        self._config = new_config
                        # Replay operator configure state onto the rebuilt policy so the
                        # hot-swap doesn't revert tuning / silently disable dumps.
                        # Key-by-key so a single key the new policy rejects (e.g. gripper
                        # params after a mimicgen->droid embodiment change) doesn't drop
                        # ALL the other (compatible) tuning — configure is not transactional,
                        # so one bad key in a bulk call would abort the rest.
                        if self._applied_config:
                            inner = getattr(new_policy, "_policy", new_policy)
                            replayed, skipped = [], []
                            for k, v in self._applied_config.items():
                                try:
                                    res = inner.configure_runtime(**{k: v})
                                    replayed.append(k)
                                    if k == "n_action_steps":
                                        self._sync_action_horizon(res, v)
                                    self._sync_reported_settings(res)
                                except Exception as exc:  # noqa: BLE001
                                    skipped.append((k, repr(exc)))
                            logger.info("reload: replayed configure keys %s", replayed)
                            if skipped:
                                logger.warning(
                                    "reload: skipped incompatible configure keys %s",
                                    [k for k, _ in skipped],
                                )
                        logger.info("reload done: %s + %s", new_config.planner_model, new_config.idm_model)
                        await websocket.send(packer.pack(dataclasses.asdict(new_config)))
                else:
                    await websocket.send(f"unknown endpoint: {endpoint!r}")
            except websockets.ConnectionClosed:
                logger.info("connection from %s closed", websocket.remote_address)
                break
            except Exception:
                # string response = error sentinel; client raises on str
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="server error; traceback in previous frame",
                )
                raise
