"""Video-generation (WAN) training experiment for vera.main.

This wires the WAN training algorithm (``vera.training.tasks.wan.{wan_t2v,wan_i2v}``)
into the standard ``BaseLightningExperiment`` fit loop, so the WAN video models
(including the cross-embodiment omni-wan) can be trained from ``vera.main``.

Composition (hydra):
  experiment: video_generation
  algorithm:  wan_t2v | wan_i2v | wan_decoder   (raw-DictConfig passthrough via the IDM registry)
  dataset:    combined_4env (MixtureDataset) or a single tiled subset
              (mimicgen / allegro_sim / allegro_real / droid_flow)

The WAN algorithm is a ``vera.training.tasks.wan.base.BasePytorchAlgo`` (a LightningModule);
``trainer.fit(self.algo, datamodule=...)`` drives forward -> flow-matching MSE loss
-> backward -> optimizer step.
"""

from __future__ import annotations

from typing import Set

import torch
from omegaconf import DictConfig

from vera.training.experiments.base_exp import BaseLightningExperiment
from vera.training.data_modules import BaseDataModule


def _force_flash_attn2() -> None:
    """Disable the FlashAttention-3 dispatch for WAN training runs.

    The WAN attention wrapper prefers FA3 (``flash_attn_interface``) whenever it
    imports. The ``flash-attn 3.0.0b1`` beta fails on Hopper (sm_90) GPUs at the
    first forward: every ``cuTensorMapEncodeTiled`` call errors with "Failed to
    initialize the TMA descriptor 999", poisoning the CUDA context so all
    subsequent kernels raise "CUDA error: invalid device function". Training uses
    FA2 instead, so flip the module-level availability flag that
    ``flash_attention`` checks at call time. It is called when a
    VideoGenerationExperiment is built, so other runs, the vendored WAN module and
    the inference servers are untouched. Set ``VERA_ENABLE_FA3=1``
    to opt back in (e.g. after a flash-attn or driver upgrade).
    """
    import os

    if os.environ.get("VERA_ENABLE_FA3"):
        return
    from vera.models.wan.modules import attention as wan_attention

    wan_attention.FLASH_ATTN_3_AVAILABLE = False


class VideoMixtureDataModule(BaseDataModule):
    """Data module that knows how to build the cross-embodiment mixture.

    ``vera.datasets.registry.build_dataset`` routes single tiled subsets
    (mimicgen / allegro_* / droid_flow) to ``VideoModelDataset`` directly, but it
    has no route for the ``combined_4env`` mixture *name* (the mixture is its own
    ``IterableDataset`` composed of subset cfgs). We detect a mixture cfg here (it
    carries ``subset/<name>`` keys) and construct ``MixtureDataset`` directly,
    leaving every non-mixture cfg on the unchanged registry path.

    This lives in the experiment/data-module layer on purpose so the
    self-contained ``vera/datasets`` package is not modified.
    """

    @staticmethod
    def _is_mixture_cfg(cfg) -> bool:
        try:
            keys = list(cfg.keys())
        except Exception:
            return False
        return any(str(k).startswith("subset/") for k in keys)

    def _build_dataset_from_cfg_node(self, *, split, cache_key, dataset_cfg_node):
        if not self._is_mixture_cfg(dataset_cfg_node):
            return super()._build_dataset_from_cfg_node(
                split=split,
                cache_key=cache_key,
                dataset_cfg_node=dataset_cfg_node,
            )

        # MixtureDataset expects "training"/"validation" splits (not "test"/"all").
        mixture_split = "validation" if split in ("validation", "test") else "training"
        if cache_key not in self._datasets:
            from omegaconf import OmegaConf
            from vera.datasets.mixture import MixtureDataset

            # MixtureDataset propagates outer fields (image_to_video, pad_to_width,
            # ...) into each subset cfg via __setitem__. Hydra composes configs in
            # struct mode (no new keys), so deep-copy to a non-struct container
            # before constructing the mixture. This is a config-layer adaptation
            # (the datasets package is untouched).
            mixture_cfg = OmegaConf.create(
                OmegaConf.to_container(dataset_cfg_node, resolve=True)
            )
            OmegaConf.set_struct(mixture_cfg, False)
            self._datasets[cache_key] = MixtureDataset(
                mixture_cfg, split=mixture_split
            )
        return self._datasets[cache_key]


class VideoGenerationExperiment(BaseLightningExperiment):
    """Train a WAN video model end-to-end via vera.main."""

    compatible_algorithms: Set[str] = {"wan_t2v", "wan_i2v", "wan_decoder"}
    compatible_datasets: Set[str] = {
        "combined_4env",
        "mimicgen",
        "allegro_sim",
        "allegro_real",
        "droid_flow",
        "droid",
        "pusht",
    }

    data_module_cls = VideoMixtureDataModule

    def __init__(self, root_cfg: DictConfig, logger=None, ckpt_path=None) -> None:
        _force_flash_attn2()
        super().__init__(root_cfg, logger, ckpt_path)

    def _build_common_callbacks(self):
        # The WAN algorithm carries non-DDP/FSDP-friendly frozen sub-modules (VAE,
        # T5, CLIP) and manages its own EMA-free optimizer; the base EMA callback
        # (which deep-copies the full parameter set) is unnecessary and memory-heavy
        # for a 14B model. Honor the experiment's ema.enable flag (default off here).
        ema_cfg = getattr(self.cfg, "ema", None)
        if ema_cfg is not None and bool(getattr(ema_cfg, "enable", False)):
            return super()._build_common_callbacks()
        return []

    def _build_strategy(self):
        # Support ddp / fsdp / single-device. The WAN
        # algo exposes ``classes_to_shard()`` for FSDP module wrapping.
        strategy = getattr(self.cfg, "strategy", None)

        if torch.cuda.device_count() <= 1:
            return "auto"

        if strategy in (None, "auto", "ddp"):
            return super()._build_strategy()

        if strategy == "fsdp":
            from datetime import timedelta

            from lightning.pytorch.strategies.fsdp import FSDPStrategy
            from torch.distributed.fsdp import BackwardPrefetch, MixedPrecision
            from torch.distributed.fsdp.wrap import ModuleWrapPolicy

            gpus_per_node = torch.cuda.device_count()
            total_gpus = self.cfg.num_nodes * gpus_per_node
            device_mesh = (
                (total_gpus // 32, 32) if total_gpus >= 32 else (1, total_gpus)
            )
            assert self.algo is not None
            return FSDPStrategy(
                mixed_precision=MixedPrecision(
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.bfloat16,
                    buffer_dtype=torch.bfloat16,
                ),
                auto_wrap_policy=ModuleWrapPolicy(self.algo.classes_to_shard()),
                state_dict_type="sharded",
                sharding_strategy="HYBRID_SHARD",
                device_mesh=device_mesh,
                backward_prefetch=BackwardPrefetch.BACKWARD_POST,
                # torch's default process-group timeout is 600 s; rank-skewed
                # phases (rank-0 wandb video encode, ~176 GB sharded ckpt saves
                # to NFS, val AR rollouts) can exceed it — the NCCL watchdog then
                # SIGABRTs every rank. The NCCL_* env vars do NOT reach this knob.
                timeout=timedelta(hours=2),
            )

        return strategy

    def _inject_dataset_metadata(self):
        # The WAN algorithm has no ``set_dataset_metadata`` hook (it is not an IDM
        # model); skip the metadata injection but still trigger datamodule.setup so
        # the dataloaders are constructed identically to the IDM path.
        if hasattr(self.data_module, "setup"):
            self.data_module.setup(stage=None)
