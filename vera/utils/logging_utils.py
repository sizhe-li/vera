from dataclasses import is_dataclass
from pathlib import Path
from typing import List, Optional

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

plt.set_loglevel("warning")

from typing import Any, Dict

from einops import rearrange
from torchmetrics.functional import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
    universal_image_quality_index,
)
from torchmetrics.image import (
    FrechetInceptionDistance,
    LearnedPerceptualImagePatchSimilarity,
)

from .distributed_utils import is_rank_zero


def _resolve_logger(logger):
    """Fallback to global wandb only on rank zero."""
    if logger is not None:
        return logger
    if not is_rank_zero():
        return None
    return wandb


def wandb_log(
    data: Dict[str, Any],
    step: int,
    commit: bool = True,
    logger=None,
):
    logger = _resolve_logger(logger)
    if logger is None:
        return

    logger.log(
        data,
        step=step,
        commit=commit,
    )


# FIXME: clean up & check this util
def log_video(
    observation_hats: List[torch.Tensor] | torch.Tensor,
    observation_gt: Optional[torch.Tensor] = None,
    step=0,
    namespace="train",
    prefix="video",
    postfix=[],
    captions=[],
    indent=0,
    context_frames=0,
    color=(255, 0, 0),
    logger=None,
    n_frames=None,
    raw_dir=None,
    fps: int = 24,
):
    """
    take in video tensors in range [-1, 1] and log into wandb

    :param observation_gt: ground-truth observation tensor of shape (batch, frame, channel, height, width)
    :param observation_hats: list of predicted observation tensor of shape (batch, frame, channel, height, width)
    :param step: an int indicating the step number
    :param namespace: a string specify a name space this video logging falls under, e.g. train, val
    :param prefix: a string specify a prefix for the video name
    :param postfix: a list of strings specify postfixes for the video name
    :param context_frames: an int indicating how many frames in observation_hat are ground truth given as context
    :param color: a tuple of 3 numbers specifying the color of the border for ground truth frames
    :param logger: optional logger to use. use global wandb if not specified
    """
    logger = _resolve_logger(logger)
    if logger is None:
        return
    if isinstance(observation_hats, torch.Tensor):
        observation_hats = [observation_hats]
    if observation_gt is None:
        observation_gt = torch.zeros_like(observation_hats[0])
    observation_gt = observation_gt.type_as(observation_hats[0])

    if isinstance(context_frames, int):
        context_frames = torch.arange(context_frames, device=observation_gt.device)
    for observation_hat in observation_hats:
        observation_hat[:, context_frames] = observation_gt[:, context_frames]

    if raw_dir is not None:
        raw_dir = Path(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        observation_gt_np, observation_hat_np = map(
            lambda x: (
                np.clip(x.detach().cpu().numpy(), a_min=0.0, a_max=1.0) * 255
            ).astype(np.uint8),
            (observation_gt, observation_hats[0]),
        )

        for i, (gt, hat) in enumerate(zip(observation_gt_np, observation_hat_np)):
            (raw_dir / f"{i + indent}").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(raw_dir / f"{i + indent}/data.npz", gt=gt, gen=hat)

            frames = [np.transpose(frame, (1, 2, 0)) for frame in hat]
            imageio.mimwrite(
                (raw_dir / f"{i + indent}") / "gen_preview.mp4",
                frames,
                fps=20,
                macro_block_size=None,
            )

    # Add red border of 1 pixel width to the context frames
    context_frames, indices = torch.meshgrid(
        context_frames,
        torch.tensor([0, -1], device=observation_gt.device, dtype=torch.long),
        indexing="ij",
    )
    for i, c in enumerate(color):
        c = c / 255.0
        for observation_hat in observation_hats:
            observation_hat[:, context_frames, i, indices, :] = c
            observation_hat[:, context_frames, i, :, indices] = c
        observation_gt[:, :, i, [0, -1], :] = c
        observation_gt[:, :, i, :, [0, -1]] = c
    video = torch.cat([*observation_hats, observation_gt], -1).detach().cpu().numpy()

    # reshape to original shape
    if n_frames is not None:
        video = rearrange(
            video, "(b n) t c h w -> b (n t) c h w", n=n_frames // video.shape[1]
        )

    video = (np.clip(video, a_min=0.0, a_max=1.0) * 255).astype(np.uint8)
    # video[..., 1:] = video[..., :1]  # remove framestack, only visualize current frame
    n_samples = len(video)
    # use wandb directly here since pytorch lightning doesn't support logging videos yet
    if isinstance(captions, str):
        captions = [captions] * n_samples
    for i in range(n_samples):
        name = f"{namespace}/{prefix}_{i + indent}" + (
            f"_{postfix[i]}" if i < len(postfix) else ""
        )
        caption = captions[i] if i < len(captions) else None
        logger.log(
            {
                name: wandb.Video(video[i], fps=fps, caption=caption, format="mp4"),
                "trainer/global_step": step,
            }
        )


def get_validation_metrics_for_videos(
    observation_hat,
    observation_gt,
    lpips_model: Optional[LearnedPerceptualImagePatchSimilarity] = None,
    fid_model: Optional[FrechetInceptionDistance] = None,
):
    """
    :param observation_hat: predicted observation tensor of shape (frame, batch, channel, height, width)
    :param observation_gt: ground-truth observation tensor of shape (frame, batch, channel, height, width)
    :param lpips_model: a torchmetrics LearnedPerceptualImagePatchSimilarity object
    :param fid_model: a torchmetrics FrechetInceptionDistance object
    :return: a tuple of metrics
    """
    batch, frame, channel, height, width = observation_hat.shape
    output_dict = {}
    # some metrics don't fully support fp16
    if observation_hat.dtype == torch.float16:
        observation_hat = observation_hat.to(torch.float32)
    if observation_gt.dtype == torch.float16:
        observation_gt = observation_gt.to(torch.float32)

    # reshape to (batch * frame, channel, height, width) for image losses
    observation_hat = observation_hat.view(-1, channel, height, width)
    observation_gt = observation_gt.view(-1, channel, height, width)

    output_dict["mse"] = mean_squared_error(observation_hat, observation_gt)
    output_dict["psnr"] = peak_signal_noise_ratio(
        observation_hat, observation_gt, data_range=2.0
    )
    output_dict["ssim"] = structural_similarity_index_measure(
        observation_hat, observation_gt, data_range=2.0
    )
    output_dict["uiqi"] = universal_image_quality_index(observation_hat, observation_gt)
    # operations for LPIPS and FID
    observation_hat = torch.clamp(observation_hat, -1.0, 1.0)
    observation_gt = torch.clamp(observation_gt, -1.0, 1.0)

    if lpips_model is not None:
        lpips_model.update(observation_hat, observation_gt)
        lpips = lpips_model.compute().item()
        # Reset the states of non-functional metrics
        output_dict["lpips"] = lpips
        lpips_model.reset()

    if fid_model is not None:
        observation_hat_uint8 = ((observation_hat + 1.0) / 2 * 255).type(torch.uint8)
        observation_gt_uint8 = ((observation_gt + 1.0) / 2 * 255).type(torch.uint8)
        fid_model.update(observation_gt_uint8, real=True)
        fid_model.update(observation_hat_uint8, real=False)
        fid = fid_model.compute()
        output_dict["fid"] = fid
        # Reset the states of non-functional metrics
        fid_model.reset()

    return output_dict


def get_sanity_metrics(x: dict, prefix: str = "") -> dict:
    """Recursively collect tensor stats for sanity logging."""
    metrics = {}
    if isinstance(x, (list, tuple)):
        for i, item in enumerate(x):
            metrics.update(get_sanity_metrics(item, f"{prefix}{i}_"))
        return metrics

    if not isinstance(x, dict):
        return metrics

    for k, v in x.items():
        key = f"{prefix}{k}"
        # Recursive dict
        if isinstance(v, dict):
            metrics.update(get_sanity_metrics(v, f"{key}_"))
        # Tensor stats
        elif isinstance(v, torch.Tensor) and v.is_floating_point():
            v_det = v.detach().to(dtype=torch.float32)
            if v_det.numel() == 0:
                metrics[f"{key}_finite_ratio"] = 1.0
                metrics[f"{key}_nan"] = 0
                metrics[f"{key}_inf"] = 0
                continue

            finite_mask = torch.isfinite(v_det)
            metrics[f"{key}_finite_ratio"] = float(finite_mask.float().mean().cpu())
            metrics[f"{key}_nan"] = int(torch.isnan(v_det).any())
            metrics[f"{key}_inf"] = int(torch.isinf(v_det).any())

            if not finite_mask.any():
                continue

            v_finite = v_det[finite_mask]
            metrics[f"{key}_mean"] = float(v_finite.mean().cpu())
            metrics[f"{key}_std"] = float(v_finite.std(unbiased=False).cpu())
            metrics[f"{key}_min"] = float(v_finite.min().cpu())
            metrics[f"{key}_max"] = float(v_finite.max().cpu())
    return metrics


def safe_asdict(obj):
    """A safe version of asdict that handles PyTorch tensors."""
    if is_dataclass(obj):
        result = {}
        for key, value in obj.__dict__.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.detach().cpu()
            else:
                result[key] = safe_asdict(value)
        return result
    elif isinstance(obj, dict):
        return {key: safe_asdict(value) for key, value in obj.items()}
    else:
        return obj


def log_video_tensor(
    name: str,
    video: np.ndarray,  # [T, H, W, C]
    step: int,
    fps: int = 12,
    caption: str | None = None,
    logger=None,
):
    wandb_log(
        {
            name: wandb.Video(
                video,
                fps=fps,
                format="mp4",
                caption=caption,
            )
        },
        step=step,
        logger=logger,
    )
