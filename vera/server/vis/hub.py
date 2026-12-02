"""VisHub: the live viewer's state, filled by the policy server after each request."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any

import cv2
import numpy as np

from vera.server.vis.render import (
    _build_flow_diff_panel,
    _compose_strip,
    _compose_vertical_panels,
    _dream_record_summary,
    _encode_jpeg,
    _encode_jpeg_frames,
    _iter_rgb_frames,
    _make_dream_rollout_record,
    _make_thumbnail,
    _normalize_flow_xy,
    _render_dream_timeline_panel,
    _summarize_action_debug,
    _summarize_numeric_dict,
    _to_uint8_rgb,
)

logger = logging.getLogger(__name__)

_HISTORY_LEN = 500
_STRIP_THUMB_HEIGHT = 72
_STRIP_MAX_FRAMES_DEFAULT = 32
_POLICY_VIDEO_FPS = 10.0
_POLICY_VIDEO_MAXLEN = 600  # ~60 s of history at 10 fps
_OBS_VIDEO_FPS = 10.0
_OBS_VIDEO_MAXLEN = 240  # enough for the observation context window
_FLOW_DIFF_HEIGHT = 200  # cv2 DIS works at this res for the diff panel
_DREAM_ROLLOUT_MAX = 8


class VisHub:
    """Thread-safe store for the latest server visualization state."""

    def __init__(
        self,
        strip_max_frames: int = _STRIP_MAX_FRAMES_DEFAULT,
        policy_video_fps: float = _POLICY_VIDEO_FPS,
        policy_video_maxlen: int = _POLICY_VIDEO_MAXLEN,
        obs_video_fps: float = _OBS_VIDEO_FPS,
        obs_video_maxlen: int = _OBS_VIDEO_MAXLEN,
    ) -> None:
        self._lock = threading.Lock()
        self._input_jpeg: bytes | None = None
        self._policy_strip_thumbs: deque[np.ndarray] = deque(maxlen=strip_max_frames)
        self._obs_strip_thumbs: deque[np.ndarray] = deque(maxlen=strip_max_frames)
        self._dream_rollouts: deque[dict[str, Any]] = deque(maxlen=_DREAM_ROLLOUT_MAX)
        self._dream_rollout_seq = 0
        self._strip_max_frames = strip_max_frames
        # Rolling video of policy visualization frames. A background thread
        # advances _video_cursor through these at policy_video_fps * rate,
        # holding at the newest frame when caught up.
        self._video_frames: list[bytes] = []
        self._video_cursor: int = 0
        self._video_maxlen = int(policy_video_maxlen)
        self._video_fps = float(policy_video_fps)
        self._video_paused = False
        self._video_rate = 1.0
        self._video_stop = threading.Event()
        # Observation buffer + parallel desired-flow buffers. Index alignment:
        # _obs_frames[i] is the obs frame at predict_request i; _obs_rgb_arrays[i]
        # is the same frame as a downscaled RGB array (uint8) for cv2 DIS;
        # _desired_flow_arrays[i] is the predicted flow surfaced by the policy
        # for that step (None if track-path / unavailable).
        self._obs_frames: list[bytes] = []
        self._obs_rgb_arrays: list[np.ndarray | None] = []
        self._desired_flow_arrays: list[np.ndarray | None] = []
        self._desired_source_rgb_arrays: list[np.ndarray | None] = []
        self._obs_cursor: int = 0
        self._obs_maxlen = int(obs_video_maxlen)
        self._obs_fps = float(obs_video_fps)
        self._obs_paused = False
        self._obs_rate = 1.0
        # Cursor sync — when True, scrubbing one cursor moves the other.
        self._sync_cursors = False
        # cv2 DIS instance (lazy). FAST preset is ~5ms on 320x240.
        self._dis = None
        self._dis_lock = threading.Lock()

        self._video_thread = threading.Thread(
            target=self._video_loop, name="vera-vis-video", daemon=True
        )
        self._video_thread.start()

        self._stats: dict[str, Any] = {
            "started_at": time.time(),
            "total_requests": 0,
            "predict_requests": 0,
            "enqueue_requests": 0,
            "last_request_kind": None,
            "last_step_index": None,
            "last_infer_ms": None,
            "last_action_abs_max": None,
            "action_chunk_remaining": None,
            "queue_len": None,
            "queue_max": None,
            "jacobian_abs_stats": None,
            "track_stats": None,
            "control_track_stats": None,
            "outlier_stats": None,
            "action_debug_summary": None,
            "metadata": {},
        }
        self._infer_ms_history: deque[float] = deque(maxlen=120)
        self._history: deque[dict[str, Any]] = deque(maxlen=_HISTORY_LEN)

    # ------------- writers (called from the policy server) -------------

    def set_metadata(self, metadata: dict[str, Any]) -> None:
        with self._lock:
            self._stats["metadata"] = dict(metadata)

    def record_request(
        self,
        *,
        kind: str,  # "predict" | "enqueue"
        input_rgb: np.ndarray | None = None,
        policy_vis: np.ndarray | None = None,
        step_index: int | None = None,
        infer_ms: float | None = None,
        action: np.ndarray | None = None,
        action_chunk_remaining: int | None = None,
        queue_len: int | None = None,
        queue_max: int | None = None,
        jacobian_abs_stats: dict[str, Any] | None = None,
        track_stats: dict[str, Any] | None = None,
        control_track_stats: dict[str, Any] | None = None,
        outlier_stats: dict[str, Any] | None = None,
        action_debug: dict[str, Any] | None = None,
        dream_rollout: dict[str, Any] | None = None,
        desired_flow: np.ndarray | None = None,
        desired_source_rgb: np.ndarray | None = None,
    ) -> None:
        input_entries: list[tuple[bytes, np.ndarray | None, np.ndarray | None]] = []
        for input_frame in _iter_rgb_frames(input_rgb):
            input_jpeg = _encode_jpeg(input_frame)
            if input_jpeg is None:
                continue
            thumbnail = _make_thumbnail(input_frame, _STRIP_THUMB_HEIGHT)
            obs_small = None
            arr = _to_uint8_rgb(input_frame)
            if arr is not None:
                h, w = arr.shape[:2]
                target_h = _FLOW_DIFF_HEIGHT
                target_w = max(1, int(round(w * target_h / max(h, 1))))
                obs_small = cv2.resize(
                    arr,
                    (target_w, target_h),
                    interpolation=cv2.INTER_AREA,
                )
            input_entries.append((input_jpeg, obs_small, thumbnail))
        policy_jpegs = _encode_jpeg_frames(policy_vis)
        flow_xy = _normalize_flow_xy(desired_flow)
        src_rgb_small = None
        if desired_source_rgb is not None:
            s = _to_uint8_rgb(desired_source_rgb)
            if s is not None:
                src_rgb_small = cv2.resize(
                    s, (
                        input_entries[0][1].shape[1],
                        input_entries[0][1].shape[0],
                    ) if input_entries and input_entries[0][1] is not None
                    else (s.shape[1], s.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
        abs_max = None
        if action is not None:
            try:
                abs_max = float(np.abs(np.asarray(action)).max())
            except (ValueError, TypeError):
                abs_max = None
        track_stats_summary = _summarize_numeric_dict(track_stats)
        control_track_stats_summary = _summarize_numeric_dict(control_track_stats)
        outlier_stats_summary = _summarize_numeric_dict(outlier_stats)
        jacobian_abs_stats_summary = _summarize_numeric_dict(jacobian_abs_stats)
        action_debug_summary = _summarize_action_debug(action_debug)
        dream_rollout_record = _make_dream_rollout_record(
            dream_rollout,
            step_index=step_index,
        )

        entry = {
            "t": time.time(),
            "kind": kind,
            "step_index": step_index,
            "infer_ms": infer_ms,
            "action_abs_max": abs_max,
            "action_chunk_remaining": action_chunk_remaining,
            "queue_len": queue_len,
            "queue_max": queue_max,
            "jacobian_abs_stats": jacobian_abs_stats_summary,
            "track_stats": track_stats_summary,
            "control_track_stats": control_track_stats_summary,
            "outlier_stats": outlier_stats_summary,
            "action_debug_summary": action_debug_summary,
            "dream_rollout": dream_rollout_record is not None,
        }

        with self._lock:
            if input_entries:
                self._input_jpeg = input_entries[-1][0]
                for entry_idx, (input_jpeg, obs_small, thumbnail) in enumerate(
                    input_entries
                ):
                    self._obs_frames.append(input_jpeg)
                    self._obs_rgb_arrays.append(obs_small)
                    self._desired_flow_arrays.append(
                        flow_xy if entry_idx == 0 else None
                    )
                    self._desired_source_rgb_arrays.append(
                        src_rgb_small if entry_idx == 0 else None
                    )
                    if thumbnail is not None:
                        self._obs_strip_thumbs.append(thumbnail)
                overflow = len(self._obs_frames) - self._obs_maxlen
                if overflow > 0:
                    del self._obs_frames[:overflow]
                    del self._obs_rgb_arrays[:overflow]
                    del self._desired_flow_arrays[:overflow]
                    del self._desired_source_rgb_arrays[:overflow]
                    self._obs_cursor = max(0, self._obs_cursor - overflow)
            if policy_jpegs:
                self._video_frames.extend(policy_jpegs)
                for frame in _iter_rgb_frames(policy_vis):
                    thumbnail = _make_thumbnail(frame, _STRIP_THUMB_HEIGHT)
                    if thumbnail is not None:
                        self._policy_strip_thumbs.append(thumbnail)
                overflow = len(self._video_frames) - self._video_maxlen
                if overflow > 0:
                    del self._video_frames[:overflow]
                    self._video_cursor = max(0, self._video_cursor - overflow)
            if dream_rollout_record is not None:
                self._dream_rollout_seq += 1
                dream_rollout_record["record_id"] = self._dream_rollout_seq
                self._dream_rollouts.append(dream_rollout_record)
            s = self._stats
            s["total_requests"] += 1
            if kind == "predict":
                s["predict_requests"] += 1
            elif kind == "enqueue":
                s["enqueue_requests"] += 1
            s["last_request_kind"] = kind
            s["last_step_index"] = step_index
            s["last_infer_ms"] = infer_ms
            s["last_action_abs_max"] = abs_max
            if infer_ms is not None:
                self._infer_ms_history.append(float(infer_ms))
            if action_chunk_remaining is not None:
                s["action_chunk_remaining"] = action_chunk_remaining
            if queue_len is not None:
                s["queue_len"] = queue_len
            if queue_max is not None:
                s["queue_max"] = queue_max
            if jacobian_abs_stats_summary is not None:
                s["jacobian_abs_stats"] = jacobian_abs_stats_summary
            if track_stats_summary is not None:
                s["track_stats"] = track_stats_summary
            if control_track_stats_summary is not None:
                s["control_track_stats"] = control_track_stats_summary
            if outlier_stats_summary is not None:
                s["outlier_stats"] = outlier_stats_summary
            if action_debug_summary is not None:
                s["action_debug_summary"] = action_debug_summary
            self._history.append(entry)

    # ------------- readers (called from the HTTP handlers) -------------

    def snapshot_stats(self) -> dict[str, Any]:
        with self._lock:
            s = dict(self._stats)
            s["uptime_s"] = time.time() - s["started_at"]
            s["history_len"] = len(self._history)
            s["video_len"] = len(self._video_frames)
            # latest dream rollout: count (for the row index) + its timeline length (for animation).
            s["dream_count"] = len(self._dream_rollouts)
            s["dream_len"] = (
                int(self._dream_rollouts[-1].get("total_len", 0) or 0)
                if self._dream_rollouts else 0
            )
            s["video_cursor"] = (
                min(self._video_cursor, max(0, len(self._video_frames) - 1))
                if self._video_frames
                else 0
            )
            s["video_maxlen"] = self._video_maxlen
            s["video_fps"] = self._video_fps
            s["video_paused"] = self._video_paused
            s["video_rate"] = self._video_rate
            s["video_tail_lag"] = (
                max(0, len(self._video_frames) - 1 - s["video_cursor"])
                if self._video_frames
                else 0
            )
            s["obs_len"] = len(self._obs_frames)
            s["obs_cursor"] = (
                min(self._obs_cursor, max(0, len(self._obs_frames) - 1))
                if self._obs_frames
                else 0
            )
            s["obs_maxlen"] = self._obs_maxlen
            s["obs_fps"] = self._obs_fps
            s["obs_paused"] = self._obs_paused
            s["obs_rate"] = self._obs_rate
            s["obs_tail_lag"] = (
                max(0, len(self._obs_frames) - 1 - s["obs_cursor"])
                if self._obs_frames
                else 0
            )
            s["sync_cursors"] = self._sync_cursors
            s["dream_rollout_len"] = len(self._dream_rollouts)
            s["dream_rollout_maxlen"] = _DREAM_ROLLOUT_MAX
            s["dream_frame_max"] = max(
                [int(r.get("total_len", 0) or 0) - 1 for r in self._dream_rollouts]
                or [0]
            )
            s["dream_latest_total_len"] = (
                int(self._dream_rollouts[-1].get("total_len", 0) or 0)
                if self._dream_rollouts
                else 0
            )
            s["dream_rollout_summaries"] = [
                _dream_record_summary(r) for r in self._dream_rollouts
            ]
            s["infer_ms_history"] = list(self._infer_ms_history)
            s["recent_history"] = list(self._history)[-180:]
            now = time.time()
            if self._history:
                s["last_request_age_s"] = max(
                    0.0, now - float(self._history[-1].get("t", now))
                )
                recent_cutoff = now - 5.0
                recent_count = sum(
                    1 for e in self._history if e.get("t", 0) >= recent_cutoff
                )
                s["recent_request_hz"] = recent_count / 5.0
            else:
                s["last_request_age_s"] = None
                s["recent_request_hz"] = 0.0
            s["has_desired_flow"] = any(
                f is not None for f in self._desired_flow_arrays
            )
            return s

    def snapshot_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)

    def snapshot_dream_rollout_summaries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [_dream_record_summary(r) for r in self._dream_rollouts]

    def snapshot_policy_jpeg(self) -> bytes | None:
        with self._lock:
            if not self._video_frames:
                return None
            idx = min(self._video_cursor, len(self._video_frames) - 1)
            return self._video_frames[idx]

    def snapshot_policy_frame_jpeg(self, pos: int) -> bytes | None:
        with self._lock:
            if not self._video_frames:
                return None
            idx = max(0, min(int(pos), len(self._video_frames) - 1))
            return self._video_frames[idx]

    def snapshot_input_jpeg(self) -> bytes | None:
        with self._lock:
            if self._obs_frames:
                idx = min(self._obs_cursor, len(self._obs_frames) - 1)
                return self._obs_frames[idx]
            return self._input_jpeg

    def snapshot_input_frame_jpeg(self, pos: int) -> bytes | None:
        with self._lock:
            if not self._obs_frames:
                return self._input_jpeg
            idx = max(0, min(int(pos), len(self._obs_frames) - 1))
            return self._obs_frames[idx]

    def snapshot_input_live_jpeg(self) -> bytes | None:
        with self._lock:
            return self._input_jpeg

    def snapshot_strip_jpeg(self, stream: str = "policy") -> bytes | None:
        with self._lock:
            if stream == "obs":
                thumbs = list(self._obs_strip_thumbs)
            else:
                thumbs = list(self._policy_strip_thumbs)
        if not thumbs:
            return None
        strip = _compose_strip(thumbs)
        if strip is None:
            return None
        return _encode_jpeg(strip)

    def snapshot_flow_diff_jpeg(self, pos: int | None = None) -> bytes | None:
        """Render desired vs achieved flow for the current obs cursor."""
        with self._lock:
            n = len(self._obs_rgb_arrays)
            if n == 0:
                return None
            if pos is None:
                idx = min(max(self._obs_cursor, 0), n - 1)
            else:
                idx = min(max(int(pos), 0), n - 1)
            curr = self._obs_rgb_arrays[idx]
            prev = self._obs_rgb_arrays[idx - 1] if idx >= 1 else None
            desired = self._desired_flow_arrays[idx]
            desired_src = self._desired_source_rgb_arrays[idx]
        if curr is None:
            return None
        # Achieved flow via cv2 DIS between prev → curr.
        achieved = None
        if prev is not None:
            try:
                prev_gray = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
                curr_gray = cv2.cvtColor(curr, cv2.COLOR_RGB2GRAY)
                with self._dis_lock:
                    if self._dis is None:
                        self._dis = cv2.DISOpticalFlow_create(
                            cv2.DISOPTICAL_FLOW_PRESET_FAST
                        )
                    achieved = self._dis.calc(prev_gray, curr_gray, None)
            except Exception as exc:  # pragma: no cover
                logger.debug("DIS flow failed: %s", exc)
                achieved = None
        return _encode_jpeg(_build_flow_diff_panel(curr, desired_src, desired, achieved))

    def snapshot_dream_rollouts_jpeg(
        self,
        frame_pos: int = 0,
        *,
        row_index: int | None = None,
        record_id: int | None = None,
    ) -> bytes | None:
        with self._lock:
            records = list(self._dream_rollouts)
        if record_id is not None:
            records = [r for r in records if r.get("record_id") == record_id]
        elif row_index is not None:
            if row_index < 0 or row_index >= len(records):
                return None
            records = [records[row_index]]
        panels = [
            panel
            for panel in (
                _render_dream_timeline_panel(record, frame_pos=frame_pos)
                for record in records
            )
            if panel is not None
        ]
        canvas = _compose_vertical_panels(panels)
        if canvas is None:
            return None
        return _encode_jpeg(canvas)

    def clear_history(self) -> None:
        with self._lock:
            self._policy_strip_thumbs.clear()
            self._obs_strip_thumbs.clear()
            self._dream_rollouts.clear()
            self._dream_rollout_seq = 0
            self._history.clear()
            self._video_frames.clear()
            self._video_cursor = 0
            self._obs_frames.clear()
            self._obs_rgb_arrays.clear()
            self._desired_flow_arrays.clear()
            self._desired_source_rgb_arrays.clear()
            self._obs_cursor = 0
            self._infer_ms_history.clear()

    # ------------- background threads -------------

    def _video_loop(self) -> None:
        # Independent base period — actual advance speed is multiplied by
        # _video_rate / _obs_rate, so the cursor can step >1 frame per tick
        # at higher rates without sleeping shorter.
        period = 1.0 / max(self._video_fps, 0.1)
        accum_v = 0.0
        accum_o = 0.0
        while not self._video_stop.wait(period):
            with self._lock:
                if not self._video_paused and self._video_frames:
                    accum_v += float(self._video_rate)
                    step = int(accum_v)
                    accum_v -= step
                    if step:
                        tail = len(self._video_frames) - 1
                        self._video_cursor = min(self._video_cursor + step, tail)
                else:
                    accum_v = 0.0
                if not self._obs_paused and self._obs_frames:
                    accum_o += float(self._obs_rate)
                    step = int(accum_o)
                    accum_o -= step
                    if step:
                        tail = len(self._obs_frames) - 1
                        self._obs_cursor = min(self._obs_cursor + step, tail)
                else:
                    accum_o = 0.0

    # ------------- policy-vis playback controls -------------

    def video_set_paused(self, paused: bool) -> None:
        with self._lock:
            self._video_paused = bool(paused)
            if self._sync_cursors:
                self._obs_paused = bool(paused)

    def video_seek(self, pos: int) -> None:
        with self._lock:
            if self._video_frames:
                tail = len(self._video_frames) - 1
                self._video_cursor = max(0, min(int(pos), tail))
            if self._sync_cursors and self._obs_frames:
                tail = len(self._obs_frames) - 1
                self._obs_cursor = max(0, min(int(pos), tail))

    def video_step(self, delta: int) -> None:
        with self._lock:
            if self._video_frames:
                tail = len(self._video_frames) - 1
                self._video_cursor = max(0, min(self._video_cursor + int(delta), tail))
                self._video_paused = True
            if self._sync_cursors and self._obs_frames:
                tail = len(self._obs_frames) - 1
                self._obs_cursor = max(0, min(self._obs_cursor + int(delta), tail))
                self._obs_paused = True

    def video_jump_to_live(self) -> None:
        with self._lock:
            if self._video_frames:
                self._video_cursor = len(self._video_frames) - 1
                self._video_paused = False
            if self._sync_cursors and self._obs_frames:
                self._obs_cursor = len(self._obs_frames) - 1
                self._obs_paused = False

    def video_set_rate(self, rate: float) -> None:
        with self._lock:
            self._video_rate = float(max(0.05, min(rate, 8.0)))
            if self._sync_cursors:
                self._obs_rate = self._video_rate

    # ------------- observation playback controls -------------

    def obs_set_paused(self, paused: bool) -> None:
        with self._lock:
            self._obs_paused = bool(paused)
            if self._sync_cursors:
                self._video_paused = bool(paused)

    def obs_seek(self, pos: int) -> None:
        with self._lock:
            if self._obs_frames:
                tail = len(self._obs_frames) - 1
                self._obs_cursor = max(0, min(int(pos), tail))
            if self._sync_cursors and self._video_frames:
                tail = len(self._video_frames) - 1
                self._video_cursor = max(0, min(int(pos), tail))

    def obs_step(self, delta: int) -> None:
        with self._lock:
            if self._obs_frames:
                tail = len(self._obs_frames) - 1
                self._obs_cursor = max(0, min(self._obs_cursor + int(delta), tail))
                self._obs_paused = True
            if self._sync_cursors and self._video_frames:
                tail = len(self._video_frames) - 1
                self._video_cursor = max(0, min(self._video_cursor + int(delta), tail))
                self._video_paused = True

    def obs_jump_to_live(self) -> None:
        with self._lock:
            if self._obs_frames:
                self._obs_cursor = len(self._obs_frames) - 1
                self._obs_paused = False
            if self._sync_cursors and self._video_frames:
                self._video_cursor = len(self._video_frames) - 1
                self._video_paused = False

    def obs_set_rate(self, rate: float) -> None:
        with self._lock:
            self._obs_rate = float(max(0.05, min(rate, 8.0)))
            if self._sync_cursors:
                self._video_rate = self._obs_rate

    def obs_replay_tail(self, frames: int = 60) -> int:
        with self._lock:
            if not self._obs_frames:
                self._obs_cursor = 0
                return 0
            n = max(1, int(frames))
            self._obs_cursor = max(0, len(self._obs_frames) - n)
            self._obs_paused = False
            return self._obs_cursor

    # ------------- sync -------------

    def sync_set(self, on: bool) -> None:
        with self._lock:
            self._sync_cursors = bool(on)
