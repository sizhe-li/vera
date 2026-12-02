from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import lightning.pytorch as pl
import numpy as np
import torch
import wandb
from lightning.pytorch.utilities.types import STEP_OUTPUT
from lightning_utilities.core.apply_func import apply_to_collection

from vera.training.profiling import ProfilingCfg, ProfilingHooks
from vera.utils.distributed_utils import rank_zero_print
from vera.utils.print_utils import cyan


@dataclass
class BasePytorchAlgoCfg:
    """
    A base configuration dataclass for Pytorch algorithms.
    """

    name: Literal[""]
    debug: bool = False
    lr: float = 1e-3
    profiling: ProfilingCfg = field(default_factory=ProfilingCfg)


class BaseLightningAlgo(pl.LightningModule, ABC):
    """
    A base class for Pytorch algorithms using Pytorch Lightning.
    See https://lightning.ai/docs/pytorch/stable/starter/introduction.html for more details.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.debug = self.cfg.debug
        super().__init__()

    @abstractmethod
    def training_step(self, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        r"""Here you compute and return the training loss and some additional metrics for e.g. the progress bar or
        logger.

        Args:
            batch: The output of your data iterable, normally a :class:`~torch.utils.data.DataLoader`.
            batch_idx: The index of this batch.
            dataloader_idx: (only if multiple dataloaders used) The index of the dataloader that produced this batch.

        Return:
            Any of these options:
            - :class:`~torch.Tensor` - The loss tensor
            - ``dict`` - A dictionary. Can include any keys, but must include the key ``'loss'``.
            - ``None`` - Skip to the next batch. This is only supported for automatic optimization.
                This is not supported for multi-GPU, TPU, IPU, or DeepSpeed.

        In this step you'd normally do the forward pass and calculate the loss for a batch.
        You can also do fancier things like multiple forward passes or something model specific.

        Example::

            def training_step(self, batch, batch_idx):
                x, y, z = batch
                out = self.encoder(x)
                loss = self.loss(out, x)
                return loss

        To use multiple optimizers, you can switch to 'manual optimization' and control their stepping:

        .. code-block:: python

            def __init__(self):
                super().__init__()
                self.automatic_optimization = False


            # Multiple optimizers (e.g.: GANs)
            def training_step(self, batch, batch_idx):
                opt1, opt2 = self.optimizers()

                # do training_step with encoder
                ...
                opt1.step()
                # do training_step with decoder
                ...
                opt2.step()

        Note:
            When ``accumulate_grad_batches`` > 1, the loss returned here will be automatically
            normalized by ``accumulate_grad_batches`` internally.

        """
        return super().training_step(*args, **kwargs)

    def configure_optimizers(self):
        """
        Return an optimizer. If you need to use more than one optimizer, refer to pytorch lightning documentation:
        https://lightning.ai/docs/pytorch/stable/common/optimization.html
        """
        parameters = self.parameters()
        return torch.optim.Adam(parameters, lr=self.cfg.lr)

    def log_video(
        self,
        key: str,
        video: Union[np.ndarray, torch.Tensor],
        mean: Union[np.ndarray, torch.Tensor, Sequence, float] = None,
        std: Union[np.ndarray, torch.Tensor, Sequence, float] = None,
        fps: int = 12,
        format: str = "mp4",
        caption: str = None,
        step: int = None,
    ):
        """
        Log video to wandb. WandbLogger in pytorch lightning does not support video logging yet, so we call wandb directly.

        Args:
            video: a numpy array or tensor, either in form (time, channel, height, width) or in the form
                (batch, time, channel, height, width). The content must be be in 0-255 if under dtype uint8
                or [0, 1] otherwise.
            mean: optional, the mean to unnormalize video tensor, assuming unnormalized data is in [0, 1].
            std: optional, the std to unnormalize video tensor, assuming unnormalized data is in [0, 1].
            key: the name of the video.
            fps: the frame rate of the video.
            format: the format of the video. Can be either "mp4" or "gif".
            caption: optional caption shown with the video.
            step: the step to log at; defaults to the global step.
        """

        if isinstance(video, torch.Tensor):
            video = video.detach().cpu()
            if video.is_floating_point():
                video = video.float()
            video = video.numpy()

        expand_shape = [1] * (len(video.shape) - 2) + [3, 1, 1]
        if std is not None:
            if isinstance(std, (float, int)):
                std = [std] * 3
            if isinstance(std, torch.Tensor):
                std = std.detach().cpu().numpy()
            std = np.array(std).reshape(*expand_shape)
            video = video * std
        if mean is not None:
            if isinstance(mean, (float, int)):
                mean = [mean] * 3
            if isinstance(mean, torch.Tensor):
                mean = mean.detach().cpu().numpy()
            mean = np.array(mean).reshape(*expand_shape)
            video = video + mean

        if video.dtype != np.uint8:
            video = np.clip(video, a_min=0, a_max=1) * 255
            video = video.astype(np.uint8)

        if not hasattr(self.logger.experiment, "log"):
            return  # wandb disabled
        self.logger.experiment.log(
            {
                key: wandb.Video(video, fps=fps, format=format, caption=caption),
            },
            step=self.global_step if step is None else step,
        )

    def register_data_mean_std(
        self,
        mean: Union[str, float, Sequence],
        std: Union[str, float, Sequence],
        namespace: str = "data",
    ):
        """
        Register mean and std of data as tensor buffer.

        Args:
            mean: the mean of data.
            std: the std of data.
            namespace: the namespace of the registered buffer.
        """
        for k, v in [("mean", mean), ("std", std)]:
            if isinstance(v, str):
                if v.endswith(".npy"):
                    v = torch.from_numpy(np.load(v))
                elif v.endswith(".pt"):
                    v = torch.load(v)
                else:
                    raise ValueError(f"Unsupported file type {v.split('.')[-1]}.")
            else:
                v = torch.tensor(v)
            self.register_buffer(f"{namespace}_{k}", v.float().to(self.device))


class BasePytorchAlgo(ProfilingHooks, BaseLightningAlgo):
    """
    Base class of the IDM, Jacobian and DFoT tasks. It adds profiling windows and dataset
    metadata, and builds the modules with ``_build_model`` in ``__init__``.
    """

    def __init__(self, cfg: BasePytorchAlgoCfg):
        super().__init__(cfg)
        self.should_validate_ema_weights = False

        self.dataset_metadata: dict[str, Any] = {}
        self._profiler: Optional[torch.profiler.profile] = None
        self._profiling_step_count = 0
        self._profiling_windows_started = 0
        self._profiling_window_active = False
        self._profiling_window_steps = 0
        self._profiling_current_window_index = 0
        self._profiling_state: Literal["idle", "window_open", "done"] = "idle"

        self._build_model()

    def set_dataset_metadata(self, metadata: dict[str, Any]) -> None:
        if getattr(self, "_dataset_metadata_set", False):
            return

        self.dataset_metadata = metadata or {}
        self._dataset_metadata_set = True

        rank_zero_print(
            cyan("[Algo] Received dataset metadata:"),
            self.dataset_metadata,
        )

    @abstractmethod
    def _build_model(self):
        """
        Create all pytorch nn.Modules here.
        """
        raise NotImplementedError

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        if self.should_validate_ema_weights:
            self._load_ema_weights_to_state_dict(checkpoint)

    def _load_ema_weights_to_state_dict(self, checkpoint: dict) -> None:
        """
        Load EMA weights to state dict.
        """
        rank_zero_print(
            cyan(
                "WARNING: should_validate_ema_weights is set to True, but cannot validate with EMA weights."
            ),
            "Please implement '_load_ema_weights_to_state_dict' in your LightningModule to validate with EMA weights.",
        )

    def gather_data(
        self, data: Union[torch.Tensor, Dict, List, Tuple], batch_dim: int = 0
    ):
        """
        Gather tensors or collections of tensors from all devices,
        and stack them along the batch dimension.
        Args:
            data: tensor or collection of tensors to gather
            batch_dim: the batch dimension of the original tensor
        """
        # if not ddp, skip gathering and return the original data
        if self.trainer.world_size == 1:
            return apply_to_collection(data, torch.Tensor, lambda x: x.to(self.device))

        # synchronize before gathering
        torch.distributed.barrier()
        gathered_data = self.all_gather(data)

        # (r ... b ...) -> (... (r b) ...)
        rearrange_fn = (
            lambda x: x.permute(
                list(range(1, batch_dim + 1))
                + [0]
                + list(range(batch_dim + 1, x.dim()))
            )
            .reshape(*x.shape[1 : batch_dim + 1], -1, *x.shape[batch_dim + 2 :])
            .contiguous()
        )

        return apply_to_collection(gathered_data, torch.Tensor, rearrange_fn)
