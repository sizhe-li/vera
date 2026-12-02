"""Point trackers (AllTracker, CoTracker, MegaFlow) that turn planned videos into motion tracks.

Exports are imported on first attribute access, so importing one tracker module does not load
the others.
"""
from vera.utils.lazy_exports import lazy_exports

_EXPORTS = {
    "AllTrackerConfig": ("vera.tracking.alltracker_inference", "AllTrackerConfig"),
    "AllTrackerInference": ("vera.tracking.alltracker_inference", "AllTrackerInference"),
    "AllTrackerInferenceOutput": ("vera.tracking.alltracker_inference", "AllTrackerInferenceOutput"),
    "CoTrackerConfig": ("vera.tracking.cotracker_inference", "CoTrackerConfig"),
    "CoTrackerInference": ("vera.tracking.cotracker_inference", "CoTrackerInference"),
    "RuntimeMotionTracks": ("vera.tracking.runtime_motion_tracks", "RuntimeMotionTracks"),
    "TrackerInferenceOutput": ("vera.tracking.runtime_motion_tracks", "TrackerInferenceOutput"),
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
