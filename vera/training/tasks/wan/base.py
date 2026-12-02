"""Base class of the WAN training tasks.

These tasks build their networks themselves, so their base does not call ``_build_model``
and has no profiling windows or dataset metadata.
"""
from vera.training.base import BaseLightningAlgo as BasePytorchAlgo

__all__ = ["BasePytorchAlgo"]
