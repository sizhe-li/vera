"""Packed-NPZ codec (one packed episode read by the unified loader).

The packed format stores each episode as a single ``.npz`` with four
kinds of entries:

  * ``traj_<key>``                     — low-dim trajectory arrays (e.g.
    ``traj_low_dim__robot0_eef_pos``), float32, shape ``(T, D)``.
  * ``frame_{i:06d}_view_{view}``      — per-frame JPEG bytes (uint8) per view.
  * ``flow_{i:06d}_view_{view}``       — per-frame optical-flow payload per view,
    ``qint8_zstd_npz`` quantized.
  * ``__packed_episode_metadata__``    — JSON blob (uint8 bytes) with
    ``num_frames``, ``views``, ``rgb_entries``, ``flow_entries``,
    ``trajectory_entries``, ``episode_id``, ``source_relative_path``.

This module reads trajectory arrays, decodes the JPEG RGB frames with PIL and decodes
the quantized flow frames with ``flow_codec.decode_flow_payload``. Entry keys are built
by the helpers in ``flow_codec``.

It is general over entry keys, views and datasets: per-dataset details (number of views,
action dim, normalization) come from the config and the per-episode packed metadata.
"""

from __future__ import annotations

import io
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict

import numpy as np

from vera.datasets.core.flow_codec import (
    decode_flow_payload,
    flow_entry_key,
    rgb_entry_key,
    trajectory_entry_key,
)

PACKED_METADATA_KEY = "__packed_episode_metadata__"


# --------------------------------------------------------------------------
# Keep file handles and small decoded trajectories separately. NPZ cannot slice
# an array without reading the complete member. Forked workers must not share
# the parent's open ZIP handles; the PID check clears inherited caches.
# --------------------------------------------------------------------------
_CACHE_PID = os.getpid()
_NPZ_CACHE: OrderedDict = OrderedDict()
_ARRAY_CACHE: OrderedDict = OrderedDict()
_ARRAY_CACHE_BYTES = 0
_MAX_OPEN_FILES = 256
_MAX_ARRAYS = 256
_MAX_ARRAY_BYTES = 64 * 1024 * 1024


def clear_packed_caches() -> None:
    """Close cached archives and discard decoded arrays in this worker."""
    global _CACHE_PID, _ARRAY_CACHE_BYTES
    for archive in _NPZ_CACHE.values():
        archive.close()
    _NPZ_CACHE.clear()
    _ARRAY_CACHE.clear()
    _ARRAY_CACHE_BYTES = 0
    _CACHE_PID = os.getpid()


def _file_cache_key(npz_path: str | Path):
    if _CACHE_PID != os.getpid():
        clear_packed_caches()
    path = Path(npz_path).absolute()
    stat = path.stat()
    return (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _open_npz_cached(key):
    if key not in _NPZ_CACHE:
        _NPZ_CACHE[key] = np.load(key[0], allow_pickle=False)
        if len(_NPZ_CACHE) > _MAX_OPEN_FILES:
            _, archive = _NPZ_CACHE.popitem(last=False)
            archive.close()
    _NPZ_CACHE.move_to_end(key)
    return _NPZ_CACHE[key]


def open_packed_npz(npz_path: str | Path):
    """Open a packed NPZ (cached). Returns a lazy ``numpy.lib.npyio.NpzFile``."""
    return _open_npz_cached(_file_cache_key(npz_path))


def load_packed_metadata(npz_path: str | Path) -> Dict[str, Any]:
    """Decode the per-episode JSON metadata embedded in the packed NPZ."""
    npz = open_packed_npz(npz_path)
    if PACKED_METADATA_KEY not in npz:
        raise KeyError(f"Missing {PACKED_METADATA_KEY} in packed episode {npz_path}")
    payload = np.asarray(npz[PACKED_METADATA_KEY], dtype=np.uint8).tobytes()
    return json.loads(payload.decode("utf-8"))


def load_packed_array(
    npz_path: str | Path,
    key: str,
    row_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Load a trajectory array from a packed NPZ.

    Resolves the ``traj_<key>`` entry and (optionally) slices rows, preferring a
    contiguous ``[start:stop]`` slice when the requested indices are consecutive.
    Row indices outside the array raise ``IndexError``.

    ``key`` is the logical trajectory key (e.g. ``low_dim/robot0_eef_pos``); the
    ``traj_``/``__`` mangling is applied internally.
    """
    entry_key = trajectory_entry_key(key)
    global _ARRAY_CACHE_BYTES
    file_key = _file_cache_key(npz_path)
    cache_key = (file_key, entry_key)
    if cache_key in _ARRAY_CACHE:
        values = _ARRAY_CACHE[cache_key]
        _ARRAY_CACHE.move_to_end(cache_key)
    else:
        npz = _open_npz_cached(file_key)
        if entry_key not in npz:
            raise KeyError(f"Missing packed entry '{entry_key}' in {npz_path}")
        values = np.asarray(npz[entry_key])
        # Avoid retaining large diagnostic arrays. Cached trajectories are immutable
        # so a caller cannot change labels seen by a later sample.
        if values.nbytes <= _MAX_ARRAY_BYTES:
            values.setflags(write=False)
            while _ARRAY_CACHE and (
                len(_ARRAY_CACHE) >= _MAX_ARRAYS
                or _ARRAY_CACHE_BYTES + values.nbytes > _MAX_ARRAY_BYTES
            ):
                _, old = _ARRAY_CACHE.popitem(last=False)
                _ARRAY_CACHE_BYTES -= old.nbytes
            _ARRAY_CACHE[cache_key] = values
            _ARRAY_CACHE_BYTES += values.nbytes
    if row_indices is None:
        return values
    row_indices = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    if row_indices.size == 0:
        return np.empty((0, *values.shape[1:]), dtype=values.dtype)
    if values.ndim == 0 or np.any(row_indices < 0) or np.any(row_indices >= values.shape[0]):
        raise IndexError(f"Trajectory row indices out of bounds for '{key}' in {npz_path}")
    contiguous = bool(np.all(row_indices[1:] == row_indices[:-1] + 1))
    if contiguous:
        start = int(row_indices[0])
        stop = int(row_indices[-1]) + 1
        return values[start:stop]
    return values[row_indices]


def decode_packed_rgb_frame(npz, frame_index: int, view: str) -> np.ndarray:
    """Decode one JPEG-packed RGB frame -> ``(H, W, 3)`` uint8."""
    from PIL import Image  # local import: only the packed path needs PIL

    key = rgb_entry_key(frame_index, view)
    payload = np.asarray(npz[key], dtype=np.uint8).tobytes()
    with Image.open(io.BytesIO(payload)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8).copy()


def decode_packed_flow_frame(npz, frame_index: int, view: str, codec: str) -> np.ndarray:
    """Decode one packed optical-flow frame -> ``(2, H, W)`` or ``(H, W, 2)`` float32.

    The caller (``view_loader``) moves the channels first to get ``(2, H, W)``.
    """
    key = flow_entry_key(frame_index, view)
    payload = np.asarray(npz[key], dtype=np.uint8).tobytes()
    return decode_flow_payload(payload, codec=codec)
