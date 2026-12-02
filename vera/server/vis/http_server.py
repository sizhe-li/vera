"""HTTP server of the live viewer: the dashboard page, MJPEG streams, JSON stats and playback
controls."""
from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from vera.server.vis.hub import VisHub
from vera.server.vis.render import _placeholder_jpeg

logger = logging.getLogger(__name__)

_BOUNDARY = "vera-vis-boundary"
_STREAM_FPS = 15.0
_DASHBOARD_HTML = (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")


class _VisHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler_cls, hub: VisHub) -> None:
        super().__init__(addr, handler_cls)
        self.hub = hub


def _make_handler() -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        @property
        def hub(self) -> VisHub:
            return self.server.hub  # type: ignore[attr-defined]

        def do_GET(self):  # noqa: N802
            from urllib.parse import urlparse, parse_qs

            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._send_html(_DASHBOARD_HTML)
            elif path == "/stats.json":
                self._send_json(self.hub.snapshot_stats())
            elif path == "/history.json":
                self._send_json({"history": self.hub.snapshot_history()})
            elif path == "/dream_rollouts.json":
                self._send_json({"dream_rollouts": self.hub.snapshot_dream_rollout_summaries()})
            elif path == "/policy.mjpg":
                self._stream_mjpg(self.hub.snapshot_policy_jpeg)
            elif path == "/policy.jpg":
                self._send_jpeg(self.hub.snapshot_policy_jpeg())
            elif path == "/policy_frame.jpg":
                pos = self._int_arg(query, "pos", default=0)
                if pos is None:
                    return
                self._send_jpeg(self.hub.snapshot_policy_frame_jpeg(pos))
            elif path == "/input.mjpg":
                self._stream_mjpg(self.hub.snapshot_input_jpeg)
            elif path == "/input.jpg":
                self._send_jpeg(self.hub.snapshot_input_jpeg())
            elif path == "/input_frame.jpg":
                pos = self._int_arg(query, "pos", default=0)
                if pos is None:
                    return
                self._send_jpeg(self.hub.snapshot_input_frame_jpeg(pos))
            elif path == "/input_live.mjpg":
                self._stream_mjpg(self.hub.snapshot_input_live_jpeg)
            elif path == "/input_live.jpg":
                self._send_jpeg(self.hub.snapshot_input_live_jpeg())
            elif path == "/queue.mjpg":
                stream = (query.get("stream", ["policy"]) or ["policy"])[0]
                self._stream_mjpg(lambda: self.hub.snapshot_strip_jpeg(stream))
            elif path == "/queue.jpg":
                stream = (query.get("stream", ["policy"]) or ["policy"])[0]
                self._send_jpeg(self.hub.snapshot_strip_jpeg(stream))
            elif path == "/flow_diff.mjpg":
                self._stream_mjpg(self.hub.snapshot_flow_diff_jpeg)
            elif path == "/flow_diff.jpg":
                pos = self._int_arg(query, "pos", default=-1)
                if pos is None:
                    return
                self._send_jpeg(
                    self.hub.snapshot_flow_diff_jpeg(None if pos < 0 else pos)
                )
            elif path == "/dream_rollouts.mjpg":
                self._stream_mjpg(self.hub.snapshot_dream_rollouts_jpeg)
            elif path == "/dream_rollouts.jpg":
                self._send_jpeg(self.hub.snapshot_dream_rollouts_jpeg())
            elif path == "/dream_rollouts_frame.jpg":
                pos = self._int_arg(query, "pos", default=0)
                if pos is None:
                    return
                row = None
                record_id = None
                if "row" in query:
                    row = self._int_arg(query, "row")
                    if row is None:
                        return
                if "id" in query:
                    record_id = self._int_arg(query, "id")
                    if record_id is None:
                        return
                self._send_jpeg(
                    self.hub.snapshot_dream_rollouts_jpeg(
                        pos,
                        row_index=row,
                        record_id=record_id,
                    )
                )
            elif path == "/video/pause":
                self.hub.video_set_paused(True)
                self._send_json({"ok": True, "paused": True})
            elif path == "/video/play":
                self.hub.video_set_paused(False)
                self._send_json({"ok": True, "paused": False})
            elif path == "/video/seek":
                pos = self._int_arg(query, "pos")
                if pos is None:
                    return
                self.hub.video_seek(pos)
                self._send_json({"ok": True, "cursor": pos})
            elif path == "/video/step":
                delta = self._int_arg(query, "delta", default=1)
                if delta is None:
                    return
                self.hub.video_step(delta)
                self._send_json({"ok": True, "delta": delta})
            elif path == "/video/rate":
                rate = self._float_arg(query, "rate", default=1.0)
                if rate is None:
                    return
                self.hub.video_set_rate(rate)
                self._send_json({"ok": True, "rate": rate})
            elif path == "/video/live":
                self.hub.video_jump_to_live()
                self._send_json({"ok": True})
            elif path == "/obs/pause":
                self.hub.obs_set_paused(True)
                self._send_json({"ok": True, "paused": True})
            elif path == "/obs/play":
                self.hub.obs_set_paused(False)
                self._send_json({"ok": True, "paused": False})
            elif path == "/obs/seek":
                pos = self._int_arg(query, "pos")
                if pos is None:
                    return
                self.hub.obs_seek(pos)
                self._send_json({"ok": True, "cursor": pos})
            elif path == "/obs/step":
                delta = self._int_arg(query, "delta", default=1)
                if delta is None:
                    return
                self.hub.obs_step(delta)
                self._send_json({"ok": True, "delta": delta})
            elif path == "/obs/rate":
                rate = self._float_arg(query, "rate", default=1.0)
                if rate is None:
                    return
                self.hub.obs_set_rate(rate)
                self._send_json({"ok": True, "rate": rate})
            elif path == "/obs/live":
                self.hub.obs_jump_to_live()
                self._send_json({"ok": True})
            elif path == "/obs/replay_tail":
                frames = self._int_arg(query, "frames", default=60)
                if frames is None:
                    return
                cursor = self.hub.obs_replay_tail(frames)
                self._send_json({"ok": True, "cursor": cursor, "frames": frames})
            elif path == "/sync":
                on = (query.get("on", ["1"]) or ["1"])[0] in ("1", "true", "True")
                self.hub.sync_set(on)
                self._send_json({"ok": True, "sync_cursors": on})
            else:
                self.send_error(404, "not found")

        # ---------- helpers ----------

        def _int_arg(self, query: dict, key: str, default: int | None = None) -> int | None:
            try:
                vals = query.get(key)
                if vals is None:
                    if default is not None:
                        return default
                    self.send_error(400, f"missing {key}")
                    return None
                return int(vals[0])
            except (ValueError, IndexError):
                self.send_error(400, f"bad {key}")
                return None

        def _float_arg(self, query: dict, key: str, default: float | None = None) -> float | None:
            try:
                vals = query.get(key)
                if vals is None:
                    if default is not None:
                        return default
                    self.send_error(400, f"missing {key}")
                    return None
                return float(vals[0])
            except (ValueError, IndexError):
                self.send_error(400, f"bad {key}")
                return None

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Any) -> None:
            body = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_jpeg(self, jpeg: bytes | None) -> None:
            body = jpeg or _placeholder_jpeg()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, private")
            self.end_headers()
            self.wfile.write(body)

        def _stream_mjpg(self, get_jpeg) -> None:
            self.send_response(200)
            self.send_header("Cache-Control", "no-store, private")
            self.send_header(
                "Content-Type", f"multipart/x-mixed-replace; boundary={_BOUNDARY}"
            )
            self.end_headers()
            period = 1.0 / _STREAM_FPS
            placeholder = _placeholder_jpeg()
            try:
                while True:
                    jpeg = get_jpeg() or placeholder
                    self.wfile.write(f"--{_BOUNDARY}\r\n".encode("ascii"))
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(
                        f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    time.sleep(period)
            except (BrokenPipeError, ConnectionResetError):
                return

    return Handler


def start_vis_server(
    hub: VisHub, host: str = "0.0.0.0", port: int = 8766
) -> _VisHTTPServer:
    handler_cls = _make_handler()
    server = _VisHTTPServer((host, port), handler_cls, hub)
    thread = threading.Thread(
        target=server.serve_forever, name="vera-vis-http", daemon=True
    )
    thread.start()
    logger.info(
        "Vis dashboard live at http://%s:%d/ (policy.mjpg, input.mjpg, flow_diff.mjpg)",
        host if host != "0.0.0.0" else "localhost",
        port,
    )
    return server
