"""Debug information and on-disk debug dumps for MotionPolicy."""
from __future__ import annotations

from datetime import datetime, timezone
import atexit
import json
import os
import queue
import threading
from pathlib import Path
import re
from typing import Any, Dict, cast

import numpy as np
import torch
from torch import Tensor

from .base_policy import PolicyObservation


class MotionPolicyDiagnosticsMixin:
    @staticmethod
    def _tensor_to_numpy_copy(value: Tensor | np.ndarray | None) -> np.ndarray | None:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy().copy()
        return np.asarray(value).copy()

    def _build_action_debug_info(
        self,
        du_pre_clip: Tensor | np.ndarray,
        du_pre_gate: Tensor | np.ndarray,
        du_final: Tensor | np.ndarray,
    ) -> dict[str, np.ndarray]:
        return {
            "action_pre_clip": cast(
                np.ndarray, self._tensor_to_numpy_copy(du_pre_clip)
            ),
            "action_pre_gate": cast(
                np.ndarray, self._tensor_to_numpy_copy(du_pre_gate)
            ),
            "action_final": cast(np.ndarray, self._tensor_to_numpy_copy(du_final)),
        }

    def _collect_policy_debug_info(
        self,
        action_debug: dict[str, np.ndarray] | None,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {}
        if action_debug is not None:
            info["action_debug"] = action_debug
        return info

    @staticmethod
    def _debug_dump_label_from_value(
        value: Any,
        *,
        fallback: str = "unset",
    ) -> str:
        if value is None:
            return fallback
        if isinstance(value, (list, tuple)):
            parts = [
                MotionPolicyDiagnosticsMixin._debug_dump_label_from_value(v, fallback="")
                for v in value[:3]
            ]
            joined = "_".join(p for p in parts if p)
            if len(value) > 3:
                joined = f"{joined}_plus{len(value) - 3}"
            return joined or fallback
        text = str(value).strip()
        return text or fallback

    @staticmethod
    def _debug_dump_slug(value: Any, *, fallback: str, max_len: int = 72) -> str:
        text = MotionPolicyDiagnosticsMixin._debug_dump_label_from_value(value, fallback=fallback)
        text = text.lower()
        text = re.sub(r"[^a-z0-9]+", "_", text)
        text = re.sub(r"_+", "_", text).strip("_")
        if not text:
            text = fallback
        return text[:max_len].strip("_") or fallback

    def _reset_debug_dump_run_state(self) -> None:
        self._debug_dump_run_dir = None
        self._debug_dump_chunk_idx = 0
        self._debug_dump_bytes_written = 0
        self._debug_dump_warned = False

    def _reset_debug_dump_run_state_locked(self) -> None:
        """Lock-guarded reset for callers NOT already holding _debug_dump_lock (reset()
        and every configure_runtime path), so the run-state counters can't be zeroed
        out from under the async writer's read-modify-write. The lock is non-reentrant —
        only call this from an unlocked context."""
        with self._debug_dump_lock:
            self._reset_debug_dump_run_state()

    def _debug_dump_model_label(self) -> str:
        explicit = getattr(self.cfg, "debug_dump_model_name", None)
        if explicit:
            return str(explicit)
        planner_cfg = getattr(self.cfg, "motion_planner", None)
        algo_path = getattr(planner_cfg, "algorithm_config_path", None)
        if algo_path:
            return Path(str(algo_path)).stem
        return "model_unknown"

    def _debug_dump_task_label(self) -> str:
        explicit = getattr(self.cfg, "debug_dump_task_name", None)
        if explicit:
            return str(explicit)
        return self._debug_dump_label_from_value(
            getattr(self.cfg, "text_conditioning", None),
            fallback="task_unset",
        )

    def _write_debug_dump_run_metadata(self, run_dir: Path) -> None:
        planner_cfg = getattr(self.cfg, "motion_planner", None)
        payload = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
            "model_name": self._debug_dump_model_label(),
            "task_name": self._debug_dump_task_label(),
            "text_conditioning": getattr(self.cfg, "text_conditioning", None),
            "action_chunk_horizon": int(getattr(self.cfg, "action_chunk_horizon", 0) or 0),
            "n_action_steps": int(getattr(self.cfg, "n_action_steps", 0) or 0),
            "context_frames": getattr(self.cfg, "context_frames", None),
            "control_view_keys": getattr(self.cfg, "control_view_keys", None),
            "motion_plan_scale": float(getattr(self.cfg, "motion_plan_scale", 0.0) or 0.0),
            "algorithm_config_path": (
                None
                if planner_cfg is None
                else getattr(planner_cfg, "algorithm_config_path", None)
            ),
            "debug_dump_dir": str(getattr(self.cfg, "debug_dump_dir", "")),
        }
        try:
            with (run_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, default=str)
                f.write("\n")
        except OSError as exc:
            self._log(f"[debug-dump] WARN failed to write run metadata: {exc}")

    def _ensure_debug_dump_run_dir(self) -> Path | None:
        if not bool(getattr(self.cfg, "debug_dump_enabled", False)):
            return None
        if self._debug_dump_run_dir is not None:
            return self._debug_dump_run_dir
        dump_dir = getattr(self.cfg, "debug_dump_dir", None)
        if not dump_dir:
            if not self._debug_dump_warned:
                self._log("[debug-dump] no debug_dump_dir set; dumps are not written")
                self._debug_dump_warned = True
            return None
        root = Path(str(dump_dir)).expanduser()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_slug = self._debug_dump_slug(
            self._debug_dump_model_label(),
            fallback="model_unknown",
        )
        task_slug = self._debug_dump_slug(
            self._debug_dump_task_label(),
            fallback="task_unset",
        )
        run_name = f"run_{stamp}__model-{model_slug}__task-{task_slug}__pid{os.getpid()}"
        run_dir = root / run_name
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            run_dir = root / f"{run_name}_{self._debug_dump_chunk_idx}"
            run_dir.mkdir(parents=True, exist_ok=True)
        self._debug_dump_run_dir = run_dir
        self._debug_dump_chunk_idx = 0
        self._debug_dump_bytes_written = 0
        self._debug_dump_warned = False
        self._write_debug_dump_run_metadata(run_dir)
        return run_dir

    def _debug_dump_budget_allows(self, run_dir: Path) -> bool:
        max_chunks = int(getattr(self.cfg, "debug_dump_max_chunks", 0) or 0)
        max_bytes = int(getattr(self.cfg, "debug_dump_max_bytes", 0) or 0)
        min_free = int(getattr(self.cfg, "debug_dump_min_free_bytes", 0) or 0)
        if max_chunks > 0 and self._debug_dump_chunk_idx >= max_chunks:
            if not self._debug_dump_warned:
                self._log(
                    f"[debug-dump] disabled after {self._debug_dump_chunk_idx} chunks "
                    f"(max={max_chunks})"
                )
                self._debug_dump_warned = True
            return False
        if max_bytes > 0 and self._debug_dump_bytes_written >= max_bytes:
            if not self._debug_dump_warned:
                self._log(
                    f"[debug-dump] disabled after {self._debug_dump_bytes_written} bytes "
                    f"(max={max_bytes})"
                )
                self._debug_dump_warned = True
            return False
        if min_free > 0:
            try:
                usage = os.statvfs(run_dir)
                free_bytes = int(usage.f_bavail * usage.f_frsize)
            except OSError as exc:
                # statvfs can throw on some FUSE/overlay/network mounts. Don't let a stat
                # FAILURE masquerade as a full disk and silently disable dumps for the whole
                # run (min_free defaults to 2 GiB, so this branch is always active). Proceed,
                # but warn once so the operator knows the free-space guard is inactive.
                if not self._debug_dump_warned:
                    self._log(
                        f"[debug-dump] WARN statvfs({run_dir}) failed: {exc}; "
                        f"free-space guard inactive (proceeding)"
                    )
                    self._debug_dump_warned = True
                free_bytes = min_free
            if free_bytes < min_free:
                if not self._debug_dump_warned:
                    self._log(
                        f"[debug-dump] disabled; free space {free_bytes} < {min_free}"
                    )
                    self._debug_dump_warned = True
                return False
        return True

    @staticmethod
    def _dump_tensor(value: Any) -> np.ndarray | None:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def _stack_vis_frame_values(
        self,
        vis_frames: list[Dict[str, Any]],
        key: str,
    ) -> np.ndarray | None:
        values = []
        for frame in vis_frames:
            value = self._dump_tensor(frame.get(key))
            if value is not None:
                values.append(value)
        if not values:
            return None
        try:
            return np.stack(values, axis=1)
        except ValueError:
            return np.asarray(values, dtype=object)

    def _dump_policy_chunk_trajectory(
        self,
        *,
        kind: str,
        obs: PolicyObservation,
        actions_raw: Tensor | None,
        actions_final: Tensor | np.ndarray | None,
        action_debug: dict[str, Any] | None,
        vis_frames: list[Dict[str, Any]],
        context_rgb: Tensor | None,
        info: dict[str, Any] | None = None,
    ) -> str | None:
        # Reserve the run dir + chunk index under the lock (shared with the async
        # writer that updates _debug_dump_bytes_written). The budget gate must read a
        # consistent (chunk_idx, bytes_written) snapshot, so it lives inside the lock.
        with self._debug_dump_lock:
            run_dir = self._ensure_debug_dump_run_dir()
            if run_dir is None or not self._debug_dump_budget_allows(run_dir):
                return None
            idx = self._debug_dump_chunk_idx
            self._debug_dump_chunk_idx += 1
        now = datetime.now(timezone.utc)
        stamp = now.strftime("%Y%m%dT%H%M%S_%fZ")
        out_path = run_dir / f"{stamp}_chunk_{idx:06d}_{kind}.npz"

        payload: dict[str, Any] = {
            "created_at_utc": np.asarray(now.isoformat()),
            "created_at_unix": np.asarray(now.timestamp(), dtype=np.float64),
            "dump_index": np.asarray(idx, dtype=np.int64),
            "kind": np.asarray(kind),
            "step_index": np.asarray(
                -1 if obs.step_index is None else int(obs.step_index),
                dtype=np.int64,
            ),
            "dt": np.asarray(float(obs.dt), dtype=np.float32),
            "action_mode": np.asarray(str(obs.action_mode)),
            "view_keys_json": np.asarray(json.dumps(list(obs.view_keys or []))),
            "view_widths": np.asarray(obs.view_widths or [], dtype=np.int64),
            "metadata_json": np.asarray(json.dumps(info or {}, default=str)),
        }

        optional_values = {
            "q_robot": obs.q_robot,
            "q_robot_trajectory": getattr(obs, "q_robot_trajectory", None),
            "state_trajectory": getattr(obs, "state_trajectory", None),
            "context_rgb": context_rgb,
            "actions_raw": actions_raw,
            "actions_final": actions_final,
        }
        if action_debug is not None:
            for key, value in action_debug.items():
                optional_values[f"action_debug_{key}"] = value
        for key in (
            "rgb",
            "target_rgb",
            "flow",
            "jacobian",
            "curr_track",
            "trgt_track",
            "curr_visible",
            "control_visible",
            "target_view_widths",
        ):
            optional_values[key] = self._stack_vis_frame_values(vis_frames, key)

        for key, value in optional_values.items():
            arr = self._dump_tensor(value)
            if arr is not None:
                payload[key] = arr

        # Copy-on-handoff (load-bearing for async correctness): _dump_tensor returns
        # `.cpu().numpy()`, which for an already-CPU tensor (e.g. client-owned q_robot /
        # state_trajectory) ALIASES the tensor's storage. The next chunk may mutate that
        # tensor while the writer thread is still compressing this payload -> torn reads.
        # A copy here detaches every array from live storage; it's cheap relative to the
        # zlib compress and dominated only by the genuinely-aliased small arrays (the big
        # GPU-sourced arrays are already fresh from `.cpu()` / `np.stack`).
        payload = {
            k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
            for k, v in payload.items()
        }

        # Hand the fully-detached payload to the writer thread and return immediately.
        item = (out_path, payload, now, idx, kind, obs.step_index)
        self._ensure_debug_dump_worker()
        q = self._debug_dump_queue
        if q is not None:
            try:
                q.put_nowait(item)
            except queue.Full:
                # Never block inference on the writer. Drops are ~impossible in practice
                # (a write is ~10x faster than a chunk) and only happen on a disk stall.
                self._log(
                    f"[debug-dump] WARN writer behind; dropping chunk {idx:06d} "
                    f"(queue full)"
                )
        return str(out_path)

    def _ensure_debug_dump_worker(self) -> None:
        """Lazily start the single daemon writer thread (no cost on non-dump runs)."""
        t = self._debug_dump_thread
        if t is not None and t.is_alive():
            return
        with self._debug_dump_lock:
            t = self._debug_dump_thread
            if t is not None and t.is_alive():
                return
            if self._debug_dump_queue is None:
                self._debug_dump_queue = queue.Queue(maxsize=8)
            self._debug_dump_thread = threading.Thread(
                target=self._debug_dump_worker_loop,
                name="vera-debug-dump-writer",
                daemon=True,
            )
            self._debug_dump_thread.start()
            if not self._debug_dump_atexit_registered:
                atexit.register(self.flush)
                self._debug_dump_atexit_registered = True

    def _debug_dump_worker_loop(self) -> None:
        q = self._debug_dump_queue
        if q is None:
            return
        while True:
            item = q.get()
            try:
                if item is None:  # shutdown sentinel
                    return
                self._debug_dump_write_one(*item)
            except Exception as exc:  # noqa: BLE001 — one bad chunk must not kill the thread
                self._log(f"[debug-dump] WARN writer error: {exc}")
            finally:
                q.task_done()

    def _debug_dump_write_one(
        self, out_path: Path, payload: dict[str, Any], now, idx: int, kind: str,
        step_index: int | None,
    ) -> None:
        # Atomic write: compress to a temp file, then os.replace into place so a reader
        # never sees a partial .npz (and a crash leaves an orphan .tmp, not a torn .npz).
        tmp_path = Path(str(out_path) + ".tmp")
        try:
            with open(tmp_path, "wb") as fh:
                np.savez_compressed(fh, **payload)
            os.replace(tmp_path, out_path)
            written = int(out_path.stat().st_size)
        except OSError as exc:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            with self._debug_dump_lock:
                if not self._debug_dump_warned:
                    self._log(f"[debug-dump] WARN failed to save {out_path}: {exc}")
                    self._debug_dump_warned = True
            return
        with self._debug_dump_lock:
            # Only charge bytes to the run that produced this chunk. reset()/configure can
            # start a new run while old-run items are still draining (we intentionally don't
            # clear the queue); charging their bytes to the new run's counter would corrupt
            # its max_bytes budget (cross-run contamination). out_path.parent is the run dir.
            if (
                self._debug_dump_run_dir is not None
                and out_path.parent == self._debug_dump_run_dir
            ):
                self._debug_dump_bytes_written += written
        manifest = {
            "path": str(out_path),
            "bytes": written,
            "created_at_utc": now.isoformat(),
            "dump_index": idx,
            "kind": kind,
            "step_index": step_index,
            "keys": sorted(payload.keys()),
        }
        try:
            with (out_path.parent / "manifest.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(manifest) + "\n")
        except OSError as exc:
            self._log(f"[debug-dump] WARN manifest append failed: {exc}")
        self._log(f"[debug-dump] wrote {out_path} ({written / 1024**2:.1f} MiB)")

    def flush(self) -> None:
        """Drain any queued chunk dumps and stop the writer (called on shutdown).

        Idempotent and safe to call when dumping was never used. The websocket
        transport's SIGTERM/SIGINT/atexit handler forwards here via the adapter.
        """
        q = self._debug_dump_queue
        t = self._debug_dump_thread
        if q is None or t is None or not t.is_alive():
            return
        try:
            q.put(None, timeout=5)
            t.join(timeout=60)
        except Exception as exc:  # noqa: BLE001
            self._log(f"[debug-dump] WARN flush failed: {exc}")

    def _jacobian_abs_stats_for_vis_frames(
        self,
        vis_frames: list[Dict[str, Any]] | None,
    ) -> dict[str, float] | None:
        if not vis_frames:
            return None
        max_samples = 1_000_000
        per_frame_samples = max(1, int(np.ceil(max_samples / len(vis_frames))))
        samples: list[Tensor] = []
        total_values = 0
        for frame in vis_frames:
            jacobian = frame.get("jacobian")
            if not isinstance(jacobian, torch.Tensor):
                continue
            values = jacobian.detach().float().abs().reshape(-1)
            total_values += int(values.numel())
            if values.numel() > per_frame_samples:
                step = max(1, int(np.ceil(values.numel() / per_frame_samples)))
                values = values[::step][:per_frame_samples]
            values = values[torch.isfinite(values)]
            if values.numel() > 0:
                samples.append(values.cpu())
        if not samples:
            return None
        vals = torch.cat(samples)
        quantiles = torch.tensor(
            [0.0, 0.5, 0.9, 0.95, 0.99, 0.999, 1.0],
            dtype=vals.dtype,
        )
        qs = torch.quantile(vals, quantiles)
        return {
            "min": float(qs[0].item()),
            "p50": float(qs[1].item()),
            "p90": float(qs[2].item()),
            "p95": float(qs[3].item()),
            "p99": float(qs[4].item()),
            "p999": float(qs[5].item()),
            "max": float(qs[6].item()),
            "mean": float(vals.mean().item()),
            "sample_count": float(vals.numel()),
            "total_count": float(total_values),
        }

    @staticmethod
    def _cpu_float_numpy(value: Tensor | np.ndarray | None) -> np.ndarray | None:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().float().numpy()
        return np.asarray(value, dtype=np.float32)

    @staticmethod
    def _adjacent_frame_mad_summary(value: Tensor | np.ndarray | None) -> dict[str, Any] | None:
        arr = MotionPolicyDiagnosticsMixin._cpu_float_numpy(value)
        if arr is None:
            return None
        if arr.ndim == 5:
            arr = arr[0]
        if arr.ndim != 4:
            return None
        if arr.shape[1] >= 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr[:, :3], (0, 2, 3, 1))
        elif arr.shape[-1] >= 3:
            arr = arr[..., :3]
        else:
            return None
        if arr.shape[0] < 2:
            return {
                "n_frames": int(arr.shape[0]),
                "n_pairs": 0,
                "values_u8": [],
            }
        diffs = np.mean(
            np.abs(arr[1:].astype(np.float32) - arr[:-1].astype(np.float32)),
            axis=(1, 2, 3),
        )
        finite = diffs[np.isfinite(diffs)]
        if finite.size == 0:
            return None
        scale = 255.0 if float(np.nanmax(np.abs(arr))) <= 2.0 else 1.0
        values = finite * scale
        return {
            "n_frames": int(arr.shape[0]),
            "n_pairs": int(values.size),
            "min_u8": float(np.min(values)),
            "p25_u8": float(np.percentile(values, 25)),
            "median_u8": float(np.median(values)),
            "p75_u8": float(np.percentile(values, 75)),
            "max_u8": float(np.max(values)),
            "lt1_u8": int(np.sum(values < 1.0)),
            "lt3_u8": int(np.sum(values < 3.0)),
            "values_u8": [float(x) for x in values.tolist()],
        }

    def _build_dream_rollout_payload(
        self,
        *,
        dream_index: int,
        context_rgb: Tensor | np.ndarray,
        future_rgb: Tensor | np.ndarray,
        exec_horizon: int,
        planner_context_len: int,
        planner_sampling_path: Any = None,
        text_conditioning: Any = None,
        text_conditioning_enabled: Any = None,
    ) -> dict[str, Any]:
        """Small server-local payload for the dashboard's per-dream rollout strip."""
        context_np = self._cpu_float_numpy(context_rgb)
        future_np = self._cpu_float_numpy(future_rgb)
        future_len = int(future_np.shape[1]) if future_np is not None and future_np.ndim >= 5 else 0
        exec_len = max(0, min(int(exec_horizon), future_len))
        return {
            "dream_index": int(dream_index),
            "context_rgb": context_np,
            "future_rgb": future_np,
            "exec_horizon": exec_len,
            "planner_context_len": int(planner_context_len),
            "action_chunk_horizon": int(self.cfg.action_chunk_horizon),
            "n_action_steps": int(self.cfg.n_action_steps),
            "planner_sampling_path": planner_sampling_path,
            "text_conditioning": text_conditioning,
            "text_conditioning_enabled": text_conditioning_enabled,
            "context_adj_mad": self._adjacent_frame_mad_summary(context_np),
            "future_adj_mad": self._adjacent_frame_mad_summary(future_np),
        }
