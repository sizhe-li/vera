"""DFoT training tasks, imported on first attribute access."""
from vera.utils.lazy_exports import lazy_exports

_EXPORTS = {
    "DFoTMotionPolicyJoint": (
        "vera.training.tasks.dfot.dfot_motion_policy_joint",
        "DFoTMotionPolicyJoint",
    ),
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
