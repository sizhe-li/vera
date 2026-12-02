"""vera.datasets.core — the shared, consumer-agnostic dataset primitives.

Load once, sample once, then adapt layout:

    sources.py       -> resolve episode paths per source (DROID/allegro_sim/mimicgen/pusht)
    packed.py        -> packed-NPZ reader (JPEG RGB, qint8 flow, trajectory arrays)
    frame_sampler.py -> one fps-aware temporal sampler
    view_loader.py   -> load every view separately -> [T, V, C, H, W]
    layout.py        -> view-layout adapter: "separate" (IDM) | "tiled" (WM)

``frame_sampler`` and ``layout`` are pure logic with no I/O. ``view_loader``, ``sources`` and
``packed`` read the data on disk (decord for videos, NPZ for packed episodes).
"""

from vera.datasets.core.frame_sampler import (
    FrameSamplerConfig,
    sample_frame_indices,
)
from vera.datasets.core.layout import (
    SEPARATE,
    TILED,
    apply_layout,
    pad_views,
    to_separate,
    to_tiled,
)

__all__ = [
    "FrameSamplerConfig",
    "sample_frame_indices",
    "SEPARATE",
    "TILED",
    "apply_layout",
    "pad_views",
    "to_separate",
    "to_tiled",
]
