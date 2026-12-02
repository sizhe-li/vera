"""Jacobian action solving and the robot-side controller.

The controller runs on the robot host and consumes ``WebsocketClientPolicy``; the replay
backend allows hardware-free testing. Exports are imported on first attribute access, so
the policy can use ``vera.controller.jacobian`` without loading the robot-side stack.
"""
from vera.utils.lazy_exports import lazy_exports

_EXPORTS = {
    "RobotBackend": ("vera.controller.robot_iface", "RobotBackend"),
    "ReplayBackend": ("vera.controller.robot_iface", "ReplayBackend"),
    "ObsBuilder": ("vera.controller.obs_builder", "ObsBuilder"),
    "ActionPlayer": ("vera.controller.action_player", "ActionPlayer"),
    "VeraController": ("vera.controller.controller", "VeraController"),
    "ControllerCfg": ("vera.controller.jacobian", "ControllerCfg"),
    "JacobianController": ("vera.controller.jacobian", "JacobianController"),
    "tikhonov_solve": ("vera.controller.jacobian", "tikhonov_solve"),
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
