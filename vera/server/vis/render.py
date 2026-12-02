"""Frame helpers of the live viewer: thumbnails, strips, JPEG encoding, flow colouring and the
planned-rollout panels."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

_JPEG_QUALITY = 80
_STRIP_SEPARATOR_PX = 2
_FLOW_DISPLAY_ABS_CLIP = 1.0e4
_DREAM_FRAME_HEIGHT = 150
_DREAM_BORDER = {
    "context": (245, 80, 80),
    "executed": (80, 150, 255),
    "lookahead": (70, 200, 120),
}


def _to_uint8_rgb(frame: np.ndarray) -> np.ndarray | None:
    """Coerce an arbitrary RGB frame into (H, W, 3) uint8."""
    if frame is None:
        return None
    arr = np.asarray(frame)
    if arr.ndim == 4:
        arr = arr[0]
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        return None
    return arr


def _make_thumbnail(frame: np.ndarray, height: int) -> np.ndarray | None:
    rgb = _to_uint8_rgb(frame)
    if rgb is None:
        return None
    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return None
    new_w = max(1, int(round(w * height / h)))
    return cv2.resize(rgb, (new_w, height), interpolation=cv2.INTER_AREA)


def _compose_strip(
    thumbs: list[np.ndarray], separator_px: int = _STRIP_SEPARATOR_PX
) -> np.ndarray | None:
    if not thumbs:
        return None
    height = thumbs[0].shape[0]
    sep = np.full((height, separator_px, 3), 32, dtype=np.uint8)
    panels: list[np.ndarray] = []
    for i, thumb in enumerate(thumbs):
        if thumb.shape[0] != height:
            thumb = cv2.resize(
                thumb,
                (max(1, int(round(thumb.shape[1] * height / thumb.shape[0]))), height),
                interpolation=cv2.INTER_AREA,
            )
        if i > 0:
            panels.append(sep)
        panels.append(thumb)
    return np.concatenate(panels, axis=1)


def _compose_vertical_panels(panels: list[np.ndarray]) -> np.ndarray | None:
    if not panels:
        return None
    width = max(int(panel.shape[1]) for panel in panels)
    rows: list[np.ndarray] = []
    for idx, panel in enumerate(panels):
        if int(panel.shape[1]) < width:
            pad_w = width - int(panel.shape[1])
            pad = np.full((panel.shape[0], pad_w, 3), 18, dtype=np.uint8)
            panel = np.concatenate([panel, pad], axis=1)
        if idx > 0:
            sep = np.full((6, width, 3), 15, dtype=np.uint8)
            rows.append(sep)
        rows.append(panel)
    return np.concatenate(rows, axis=0)


def _encode_jpeg(frame: np.ndarray) -> bytes | None:
    arr = _to_uint8_rgb(frame)
    if arr is None:
        return None
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(
        ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY]
    )
    if not ok:
        return None
    return buf.tobytes()


def _encode_jpeg_frames(frames: np.ndarray | None) -> list[bytes]:
    """Encode one RGB frame or a batched [T,H,W,3] RGB sequence."""
    if frames is None:
        return []
    arr = np.asarray(frames)
    if arr.ndim == 4:
        encoded: list[bytes] = []
        for frame in arr:
            jpeg = _encode_jpeg(frame)
            if jpeg is not None:
                encoded.append(jpeg)
        return encoded
    jpeg = _encode_jpeg(arr)
    return [] if jpeg is None else [jpeg]


def _iter_rgb_frames(frames: np.ndarray | None) -> list[np.ndarray]:
    """Return one RGB frame or every frame in a [T,H,W,3] sequence."""
    if frames is None:
        return []
    arr = np.asarray(frames)
    if arr.ndim == 4:
        return [arr[i] for i in range(arr.shape[0])]
    return [arr]


def _normalize_flow_xy(flow: np.ndarray | None) -> np.ndarray | None:
    """Coerce a flow array into (H, W, 2) float32. Accepts (2,H,W) or (H,W,2)."""
    if flow is None:
        return None
    f = np.asarray(flow)
    if f.ndim == 4:
        f = f[0]
    if f.ndim != 3:
        return None
    if f.shape[0] == 2 and f.shape[-1] != 2:
        f = np.transpose(f, (1, 2, 0))
    if f.shape[-1] != 2:
        return None
    return _sanitize_flow_xy(f)


def _sanitize_flow_xy(flow_xy: np.ndarray) -> np.ndarray:
    """Return finite, display-bounded (H, W, 2) float32 flow for OpenCV paths."""
    arr = np.asarray(flow_xy)
    if arr.shape[-1] != 2:
        raise ValueError(f"Expected flow with final dim 2, got {arr.shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        f64 = np.asarray(arr, dtype=np.float64)
        f64 = np.nan_to_num(
            f64,
            copy=True,
            nan=0.0,
            posinf=_FLOW_DISPLAY_ABS_CLIP,
            neginf=-_FLOW_DISPLAY_ABS_CLIP,
        )
        np.clip(f64, -_FLOW_DISPLAY_ABS_CLIP, _FLOW_DISPLAY_ABS_CLIP, out=f64)
        return f64.astype(np.float32, copy=False)


def _flow_magnitude(flow_xy: np.ndarray) -> np.ndarray:
    """Overflow-resistant flow magnitude for display/stat paths."""
    f = _sanitize_flow_xy(flow_xy)
    return np.hypot(f[..., 0], f[..., 1])


def _display_max_mag(mag: np.ndarray, fallback: float = 1.0) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        vals = np.asarray(mag, dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        finite = np.clip(finite, 0.0, _FLOW_DISPLAY_ABS_CLIP)
    if finite.size == 0:
        return float(fallback)
    with np.errstate(over="ignore", invalid="ignore"):
        value = float(np.percentile(finite, 99.0))
    if not np.isfinite(value):
        return float(fallback)
    return max(value, float(fallback))


def _flow_to_color(flow_xy: np.ndarray, max_mag: float | None = None) -> np.ndarray:
    """HSV color-coded flow. (H,W,2) → (H,W,3) uint8 RGB."""
    flow_xy = _sanitize_flow_xy(flow_xy)
    fx, fy = flow_xy[..., 0], flow_xy[..., 1]
    mag = np.hypot(fx, fy)
    ang = (np.arctan2(fy, fx) + np.pi) * (180.0 / np.pi) / 2.0  # OpenCV hue [0,180)
    if max_mag is None or not np.isfinite(max_mag) or max_mag <= 0.0:
        max_mag = _display_max_mag(mag)
    val = np.clip(mag / max_mag, 0.0, 1.0) * 255.0
    hsv = np.zeros((*flow_xy.shape[:2], 3), dtype=np.uint8)
    hsv[..., 0] = np.nan_to_num(
        ang, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.nan_to_num(
        val, nan=0.0, posinf=255.0, neginf=0.0
    ).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def _label_panel(img: np.ndarray, text: str) -> np.ndarray:
    """Stamp a small label bar at the top of an RGB image."""
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (15, 17, 24), -1)
    cv2.putText(
        out, text, (8, 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (231, 233, 238), 1, cv2.LINE_AA,
    )
    return out


def _diff_to_color(diff_mag: np.ndarray, max_mag: float | None = None) -> np.ndarray:
    """Single-channel magnitude → RGB heat (uses cv2.COLORMAP_INFERNO)."""
    with np.errstate(over="ignore", invalid="ignore"):
        diff_mag64 = np.asarray(diff_mag, dtype=np.float64)
        diff_mag64 = np.nan_to_num(
            diff_mag64,
            copy=True,
            nan=0.0,
            posinf=_FLOW_DISPLAY_ABS_CLIP,
            neginf=0.0,
        )
        np.clip(diff_mag64, 0.0, _FLOW_DISPLAY_ABS_CLIP, out=diff_mag64)
        diff_mag = diff_mag64.astype(np.float32, copy=False)
    if max_mag is None or not np.isfinite(max_mag) or max_mag <= 0.0:
        max_mag = _display_max_mag(diff_mag)
    norm = np.clip(diff_mag / max_mag, 0.0, 1.0) * 255.0
    bgr = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _rollout_frame_to_uint8(frame: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim != 3 or arr.shape[-1] != 3:
        return None
    if np.issubdtype(arr.dtype, np.floating):
        finite = arr[np.isfinite(arr)]
        min_val = float(np.min(finite)) if finite.size else 0.0
        if min_val < -0.05:
            arr = (np.clip(arr, -1.0, 1.0) + 1.0) * 0.5
        else:
            arr = np.clip(arr, 0.0, 1.0)
        return (arr * 255.0).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _rollout_rgb_frames(value: Any) -> list[np.ndarray]:
    if value is None:
        return []
    arr = np.asarray(value)
    if arr.ndim == 5:
        arr = arr[0]
    if arr.ndim != 4:
        return []
    if arr.shape[1] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.shape[-1] != 3:
        return []
    frames = []
    for idx in range(int(arr.shape[0])):
        frame = _rollout_frame_to_uint8(arr[idx])
        if frame is not None:
            frames.append(frame)
    return frames


def _draw_role_border(frame: np.ndarray, role: str, *, thickness: int = 3) -> np.ndarray:
    out = frame.copy()
    color = _DREAM_BORDER[role]
    cv2.rectangle(
        out,
        (0, 0),
        (max(0, out.shape[1] - 1), max(0, out.shape[0] - 1)),
        color,
        thickness,
    )
    return out


def _text_bar(width: int, text: str, *, height: int = 24) -> np.ndarray:
    width = max(320, int(width))
    bar = np.full((height, width, 3), 18, dtype=np.uint8)
    cv2.putText(
        bar,
        text[:260],
        (8, min(height - 6, 17)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (231, 233, 238),
        1,
        cv2.LINE_AA,
    )
    return bar


def _pad_rgb_width(img: np.ndarray, width: int, *, value: int = 12) -> np.ndarray:
    if int(img.shape[1]) >= width:
        return img
    pad_w = width - int(img.shape[1])
    pad = np.full((img.shape[0], pad_w, 3), value, dtype=img.dtype)
    return np.concatenate([img, pad], axis=1)


def _resize_rollout_frame(frame: np.ndarray) -> np.ndarray | None:
    arr = _to_uint8_rgb(frame)
    if arr is None:
        return None
    h, w = arr.shape[:2]
    if h <= 0 or w <= 0:
        return None
    target_h = _DREAM_FRAME_HEIGHT
    target_w = max(1, int(round(w * target_h / h)))
    return cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _make_dream_rollout_record(
    dream_rollout: dict[str, Any] | None,
    *,
    step_index: int | None = None,
) -> dict[str, Any] | None:
    if not isinstance(dream_rollout, dict):
        return None
    context = [
        frame for frame in (_resize_rollout_frame(f) for f in _rollout_rgb_frames(
            dream_rollout.get("context_rgb")
        ))
        if frame is not None
    ]
    future = [
        frame for frame in (_resize_rollout_frame(f) for f in _rollout_rgb_frames(
            dream_rollout.get("future_rgb")
        ))
        if frame is not None
    ]
    if not context and not future:
        return None
    exec_horizon = max(0, int(dream_rollout.get("exec_horizon", 0) or 0))
    exec_horizon = min(exec_horizon, len(future))
    return {
        "context": context,
        "future": future,
        "exec_horizon": exec_horizon,
        "dream_index": dream_rollout.get("dream_index", "?"),
        "planner_context_len": dream_rollout.get("planner_context_len", len(context)),
        "planner_sampling_path": dream_rollout.get("planner_sampling_path") or "planner",
        "step_index": step_index,
        "total_len": len(context) + len(future),
        "context_adj_mad": dream_rollout.get("context_adj_mad"),
        "future_adj_mad": dream_rollout.get("future_adj_mad"),
    }


def _dream_record_summary(record: dict[str, Any]) -> dict[str, Any]:
    context = record.get("context") or []
    future = record.get("future") or []
    return {
        "record_id": record.get("record_id"),
        "dream_index": record.get("dream_index"),
        "step_index": record.get("step_index"),
        "context_len": len(context),
        "future_len": len(future),
        "exec_horizon": int(record.get("exec_horizon", 0) or 0),
        "total_len": int(record.get("total_len", len(context) + len(future)) or 0),
        "planner_context_len": record.get("planner_context_len"),
        "planner_sampling_path": record.get("planner_sampling_path"),
        "context_adj_mad": record.get("context_adj_mad"),
        "future_adj_mad": record.get("future_adj_mad"),
    }


def _dream_frame_for_pos(
    record: dict[str, Any],
    frame_pos: int,
) -> tuple[np.ndarray, str, int] | None:
    context = record.get("context") or []
    future = record.get("future") or []
    total_len = int(record.get("total_len", len(context) + len(future)) or 0)
    if total_len <= 0:
        return None
    idx = min(max(0, int(frame_pos)), total_len - 1)
    if idx < len(context):
        return context[idx], "context", idx
    future_idx = idx - len(context)
    role = "executed" if future_idx < int(record.get("exec_horizon", 0) or 0) else "lookahead"
    if not future:
        return None
    future_idx = min(max(0, future_idx), len(future) - 1)
    return future[future_idx], role, idx


def _render_dream_timeline_panel(
    record: dict[str, Any],
    *,
    frame_pos: int,
) -> np.ndarray | None:
    picked = _dream_frame_for_pos(record, frame_pos)
    if picked is None:
        return None
    frame, role, idx = picked
    frame = _draw_role_border(frame, role, thickness=5)
    total_len = max(1, int(record.get("total_len", 1) or 1))
    context_len = len(record.get("context") or [])
    exec_horizon = int(record.get("exec_horizon", 0) or 0)
    lookahead = max(0, len(record.get("future") or []) - exec_horizon)
    dream_index = record.get("dream_index", "?")
    step_index = record.get("step_index", "?")
    header = _text_bar(
        frame.shape[1],
        (
            f"dream {dream_index}  step {step_index}  frame {idx}/{total_len - 1}  "
            f"{role}  context {context_len} | executed {exec_horizon} | "
            f"lookahead {lookahead}"
        ),
    )
    frame = _pad_rgb_width(frame, header.shape[1])
    return np.concatenate([header, frame], axis=0)


def _finite_float(value: Any) -> float | None:
    try:
        arr = np.asarray(value)
        if arr.size != 1:
            return None
        scalar = float(arr.reshape(-1)[0])
    except (TypeError, ValueError):
        return None
    return scalar if np.isfinite(scalar) else None


def _summarize_numeric_dict(stats: Any) -> dict[str, float] | None:
    if not isinstance(stats, dict):
        return None
    out: dict[str, float] = {}
    for key, value in stats.items():
        scalar = _finite_float(value)
        if scalar is not None:
            out[str(key)] = scalar
    return out or None


def _summarize_array(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    try:
        original = np.asarray(value)
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return {
        "shape": [int(dim) for dim in original.shape],
        "norm": float(np.linalg.norm(finite)),
        "max_abs": float(np.max(np.abs(finite))),
        "mean_abs": float(np.mean(np.abs(finite))),
    }


def _summarize_action_debug(action_debug: Any) -> dict[str, Any] | None:
    if not isinstance(action_debug, dict):
        return None
    out: dict[str, Any] = {}
    for key in ("action_pre_clip", "action_pre_gate", "action_final"):
        summary = _summarize_array(action_debug.get(key))
        if summary is not None:
            out[key] = summary
    return out or None


def _build_flow_diff_panel(
    curr_rgb: np.ndarray,
    desired_src_rgb: np.ndarray | None,
    desired_flow: np.ndarray | None,
    achieved_flow: np.ndarray | None,
) -> np.ndarray:
    """3-up panel: desired flow | achieved flow | |Δ| heat. Returns RGB uint8."""
    h, w = curr_rgb.shape[:2]
    blank = np.full((h, w, 3), 30, dtype=np.uint8)

    # Resize desired flow into curr space if shapes differ.
    desired_resized = None
    if desired_flow is not None and desired_flow.size > 0:
        df = _normalize_flow_xy(desired_flow)
        if df is not None:
            if df.shape[:2] != (h, w):
                sx = w / max(df.shape[1], 1)
                sy = h / max(df.shape[0], 1)
                df = cv2.resize(df, (w, h), interpolation=cv2.INTER_LINEAR)
                df[..., 0] *= sx
                df[..., 1] *= sy
            desired_resized = _sanitize_flow_xy(df)

    achieved_resized = None
    if achieved_flow is not None:
        ac = _normalize_flow_xy(achieved_flow)
        if ac is not None:
            if ac.shape[:2] != (h, w):
                sx = w / max(ac.shape[1], 1)
                sy = h / max(ac.shape[0], 1)
                ac = cv2.resize(ac, (w, h), interpolation=cv2.INTER_LINEAR)
                ac[..., 0] *= sx
                ac[..., 1] *= sy
            achieved_resized = _sanitize_flow_xy(ac)

    # Pick a shared max magnitude so all three panels share a scale.
    mags = []
    for fxy in (desired_resized, achieved_resized):
        if fxy is not None:
            mags.append(_display_max_mag(_flow_magnitude(fxy)))
    shared_max = max(mags) if mags else 1.0
    shared_max = max(shared_max, 1.0) if np.isfinite(shared_max) else 1.0

    desired_panel = (
        _flow_to_color(desired_resized, max_mag=shared_max)
        if desired_resized is not None else blank
    )
    achieved_panel = (
        _flow_to_color(achieved_resized, max_mag=shared_max)
        if achieved_resized is not None else blank
    )
    if desired_resized is not None and achieved_resized is not None:
        diff = _flow_magnitude(desired_resized - achieved_resized)
        diff_panel = _diff_to_color(diff, max_mag=shared_max)
    else:
        diff_panel = blank.copy()

    desired_panel = _label_panel(
        desired_panel,
        "DESIRED (model)" if desired_resized is not None else "desired flow unavailable",
    )
    achieved_panel = _label_panel(
        achieved_panel,
        "ACHIEVED (cv2 DIS)" if achieved_resized is not None else "need 2 obs frames",
    )
    diff_panel = _label_panel(
        diff_panel,
        f"|Δ| max={shared_max:.1f}px" if (
            desired_resized is not None and achieved_resized is not None
        ) else "diff: need both flows",
    )
    sep = np.full((h, _STRIP_SEPARATOR_PX, 3), 32, dtype=np.uint8)
    return np.concatenate(
        [desired_panel, sep, achieved_panel, sep, diff_panel], axis=1
    )


_PLACEHOLDER_CACHE: bytes | None = None


def _placeholder_jpeg() -> bytes:
    global _PLACEHOLDER_CACHE
    if _PLACEHOLDER_CACHE is not None:
        return _PLACEHOLDER_CACHE
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.putText(
        img, "waiting for frames...", (18, 95),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1, cv2.LINE_AA,
    )
    _PLACEHOLDER_CACHE = _encode_jpeg(img[..., ::-1]) or b""
    return _PLACEHOLDER_CACHE
