"""Checkpoint readers and explicit state-key adapters shared by model runtimes."""

from __future__ import annotations

import gc
import logging
import pickle
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from typing import Any

import torch


def load_legacy_checkpoint(path, *, map_location="cpu", mmap=False):
    """Read a trusted legacy checkpoint containing serialized Python objects."""
    return torch.load(path, map_location=map_location, mmap=mmap, weights_only=False)


def load_checkpoint_weights_only(path, *, map_location="cpu", mmap=True):
    """Read a tensor-only checkpoint, or fall back to a full load for WAN checkpoints
    that also hold Python objects."""
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata

    try:
        with torch.serialization.safe_globals([ListConfig, DictConfig, ContainerMetadata]):
            return torch.load(path, mmap=mmap, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError:
        logging.warning(
            "Falling back to torch.load(..., weights_only=False) for trusted WAN "
            "checkpoint %s because it contains non-tensor Python objects.",
            path,
        )
        return load_legacy_checkpoint(path, map_location=map_location, mmap=mmap)


def checkpoint_state_dict(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    """Accept a Lightning checkpoint or a bare state dictionary."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Checkpoint must contain a state dictionary")
    state_dict = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state_dict, Mapping):
        raise TypeError("Checkpoint state_dict must be a mapping")
    return state_dict


def _without_compile_wrappers(key: str) -> str:
    return ".".join(part for part in key.split(".") if part != "_orig_mod")


def adapt_state_dict_prefixes(
    state_dict: Mapping[str, Any], *, target_keys: Iterable[str] | None = None
) -> OrderedDict[str, Any]:
    """Match compiled/uncompiled module paths without dropping unrelated weights.

    When target_keys are supplied, the target model determines whether compile
    wrappers belong in the result. Ambiguous keys raise instead of overwriting.
    """
    targets: dict[str, str] = {}
    for key in target_keys or ():
        canonical = _without_compile_wrappers(key)
        if canonical in targets and targets[canonical] != key:
            raise ValueError(f"Ambiguous target checkpoint keys: {targets[canonical]!r}, {key!r}")
        targets[canonical] = key
    adapted = OrderedDict()
    origins: dict[str, str] = {}
    for key, value in state_dict.items():
        canonical = _without_compile_wrappers(key)
        destination = targets.get(canonical, canonical)
        if destination in adapted:
            raise ValueError(f"Checkpoint key collision: {origins[destination]!r}, {key!r}")
        adapted[destination] = value
        origins[destination] = key
    metadata = getattr(state_dict, "_metadata", None)
    if metadata is not None:
        # Compiled wrappers add metadata for both the wrapper and inner module;
        # the inner module's version takes precedence after removing wrappers.
        adapted._metadata = OrderedDict(  # type: ignore[attr-defined]
            (_without_compile_wrappers(key), value) for key, value in metadata.items()
        )
    return adapted


def extract_wan_state_dict(
    checkpoint: Mapping[str, Any], *, prefix: str | None = "model."
) -> OrderedDict[str, Any]:
    """Extract WAN DiT weights from raw, single-, double-, or compiled-prefix exports."""
    raw = adapt_state_dict_prefixes(checkpoint_state_dict(checkpoint))
    prefixes = tuple(dict.fromkeys(("model.model.", prefix or "model.", "")))
    candidates = []
    for candidate_prefix in prefixes:
        candidate = OrderedDict(
            (key[len(candidate_prefix):], value)
            for key, value in raw.items()
            if key.startswith(candidate_prefix)
        )
        if not candidate:
            continue
        candidates.append((candidate_prefix, candidate))
        if any(key.startswith("patch_embedding") for key in candidate):
            return candidate
    # Tiny/test models may have no patch embedding. Preserve the most specific
    # recognized export prefix while retaining support for bare model weights.
    for candidate_prefix, candidate in candidates:
        if candidate_prefix:
            return candidate
    if candidates and all(isinstance(value, torch.Tensor) for value in raw.values()):
        return raw
    raise RuntimeError("Checkpoint contains no WAN model weights under the expected prefixes")


def load_wan_tuned_state_dict(path, *, prefix: str | None = "model."):
    checkpoint = load_checkpoint_weights_only(path, map_location="cpu", mmap=True)
    state_dict = extract_wan_state_dict(checkpoint, prefix=prefix)
    del checkpoint
    gc.collect()
    logging.info("[wan] loaded %d tuned weights from %s", len(state_dict), path)
    return state_dict
