"""Live MJPEG visualization server for the VERA policy server.

Runs a small HTTP server in a daemon thread alongside the websocket policy
server. Exposes:

    /                 — dashboard HTML (auto-refreshing stats + MJPEG feeds)
    /policy.mjpg      — MJPEG stream of the latest policy visualization frame
    /policy_frame.jpg?pos=N — exact policy visualization frame
    /input.mjpg       — MJPEG stream of the observation playback cursor
    /input_frame.jpg?pos=N — exact observation history frame
    /input_live.mjpg  — MJPEG stream of the latest incoming RGB observation
    /flow_diff.mjpg   — desired (model) vs achieved (cv2 DIS) flow side-by-side
    /flow_diff.jpg?pos=N — flow panel for an exact observation frame
    /dream_rollouts.mjpg — recent per-inference context/executed/lookahead strips
    /queue.mjpg       — MJPEG filmstrip of context window thumbnails (policy)
    /queue.mjpg?stream=obs — filmstrip of observation history thumbnails
    /stats.json       — JSON with the latest stats (queue, step, action, etc.)

Playback controls (HTTP GET):
    /video/play, /video/pause, /video/live
    /video/seek?pos=N
    /video/step?delta=±1     — frame-by-frame step
    /video/rate?rate=1.0     — playback rate multiplier (0.25..4)
    /obs/play, /obs/pause, /obs/live, /obs/seek, /obs/step, /obs/rate
    /obs/replay_tail?frames=N — jump to the last N obs frames and play forward
    /sync?on=1               — link policy + obs cursors (keyboard scrubs both)

Design: the policy server pushes frames/stats into a `VisHub` after each
request; the HTTP handlers read from the hub under a lock. Frame encoding
(JPEG) happens at push time so readers are cheap. Achieved optical flow is
computed lazily on-demand from the obs buffer using cv2 DIS — no GPU needed.
"""
from vera.server.vis.hub import VisHub
from vera.server.vis.http_server import start_vis_server

__all__ = ["VisHub", "start_vis_server"]
