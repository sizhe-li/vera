"""VERA: video planning with embodiment-specific inverse dynamics.

Networks live in ``vera.models``, training tasks in ``vera.training``, planning
pipelines in ``vera.planning`` and point trackers in ``vera.tracking``. Importing
``vera`` installs aliases so module paths from the previous layout (``vera.idm``,
``vera.video_model``, ``vera.experiments``, ``vera.policy.world_models``) resolve to
the same module objects. The top-level import stays light; import the subpackage
you need explicitly.
"""
from .compat.imports import install_legacy_imports

__version__ = "0.0.1"
install_legacy_imports()


def enable_legacy_ckpt_loading():
    """Resolve pre-rename ``okto.*`` class paths pickled in old checkpoints.

    Opt-in, so it never shadows an installed ``okto`` package. Call it before
    ``torch.load`` of a trusted legacy checkpoint.
    """
    install_legacy_imports(include_okto=True)


__all__ = ["__version__", "enable_legacy_ckpt_loading"]
