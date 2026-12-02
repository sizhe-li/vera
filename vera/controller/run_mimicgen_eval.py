"""Previous location of ``RemotePolicy``, which is now in ``vera.eval.remote_policy``."""
from vera.eval.remote_policy import RemotePolicy

__all__ = ["RemotePolicy"]


if __name__ == "__main__":
    raise SystemExit(
        "The command line of this module was removed in this release; evaluate with "
        "python -m vera.eval.mimicgen (--demos for demonstration starts), see docs/EVALUATION.md."
    )
