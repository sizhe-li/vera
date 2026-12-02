from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
from lightning.pytorch.utilities import grad_norm
from lightning.pytorch.utilities.types import STEP_OUTPUT
from omegaconf import DictConfig
from torch import Tensor
from torch.optim.optimizer import Optimizer
from tqdm import tqdm
from transformers import get_scheduler

from vera.training.base import (
    BasePytorchAlgo,
)
from vera.utils.distributed_utils import (
    is_rank_zero,
    rank_zero_print,
)
from vera.utils.logging_utils import get_sanity_metrics, log_video
from vera.training.tensor_formatting import flatten_batch_view_dim, flatten_time_dim
from vera.utils.print_utils import cyan
from vera.utils.torch_utils import (
    bernoulli_tensor,
)

from vera.models.dfot.diffusion import ContinuousDiffusion, DiscreteDiffusion
from vera.models.dfot.history_guidance import HistoryGuidance


class DFoTMotionPolicyJoint(BasePytorchAlgo):
    """
    An algorithm for training and evaluating
    Diffusion Forcing Transformer (DFoT) for video generation.
    """

    def __init__(self, cfg: DictConfig):
        # 1. Shape
        self.x_shape = list(cfg.x_shape)
        self.frame_skip = cfg.frame_skip
        self.chunk_size = cfg.chunk_size
        self.external_cond_dim = cfg.external_cond_dim * (
            cfg.frame_skip if cfg.external_cond_stack else 1
        )

        # 2. Latent
        self.is_latent_diffusion = cfg.latent.enable
        self.is_latent_online = cfg.latent.type == "online"
        self.temporal_downsampling_factor = cfg.latent.downsampling_factor[0]
        self.is_latent_video_vae = self.temporal_downsampling_factor > 1
        if self.is_latent_diffusion:
            self.x_shape = [cfg.latent.num_channels] + [
                d // cfg.latent.downsampling_factor[1] for d in self.x_shape[1:]
            ]
            if self.is_latent_video_vae:
                self.check_video_vae_compatibility(cfg)

        # 3. Diffusion
        self.use_causal_mask = cfg.diffusion.use_causal_mask
        self.timesteps = cfg.diffusion.timesteps
        self.sampling_timesteps = cfg.diffusion.sampling_timesteps
        self.clip_noise = cfg.diffusion.clip_noise
        if "cum_snr_decay" in cfg.diffusion.loss_weighting:
            cfg.diffusion.loss_weighting.cum_snr_decay = (
                cfg.diffusion.loss_weighting.cum_snr_decay**cfg.frame_skip
            )
        self.is_full_sequence = (
            cfg.noise_level == "random_uniform"
            and not cfg.fixed_context.enabled
            and not cfg.variable_context.enabled
        )

        # 4. Logging
        self.logging = cfg.logging
        self.tasks = ["prediction"] if cfg.tasks.prediction.enabled else []
        self.num_logged_videos = 0
        self.generator = None

        # 5. Supervision: "flow" = reconstruction only; "tracks" = motion track loss only; "flow+tracks" = both
        self.supervision = getattr(cfg, "supervision", "flow")
        self.flow_loss_weight = getattr(cfg, "flow_loss_weight", 1.0)
        self.track_loss_weight = getattr(cfg, "track_loss_weight", 1.0)
        print(
            cyan(
                f"[DFOTJoint Init] Supervision: {self.supervision} | Tasks: {self.tasks} | Latent Diffusion: {self.is_latent_diffusion} | x_shape: {self.x_shape}"
            )
        )

        super().__init__(cfg)

    # ---------------------------------------------------------------------
    # Prepare Model, Optimizer, and Metrics
    # ---------------------------------------------------------------------

    def _build_model(self):
        # 1. Diffusion model
        diffusion_cls = (
            ContinuousDiffusion
            if self.cfg.diffusion.is_continuous
            else DiscreteDiffusion
        )

        if self.cfg.compile:
            # NOTE: this compiling is only for training speedup
            if self.cfg.compile == "true_without_ddp_optimizer":
                # NOTE: `cfg.compile` should be set to this value when using `torch.compile` with DDP & Gradient Checkpointing
                # Otherwise, torch.compile will raise an error.
                # Reference: https://github.com/pytorch/pytorch/issues/104674
                # pylint: disable=protected-access
                torch._dynamo.config.optimize_ddp = False
            assert (
                self.cfg.diffusion.is_continuous
            ), "`torch.compile` is only verified for continuous-time diffusion models. To use it for discrete-time models, it should be tested, including # graph breaks"

        self.diffusion_model = torch.compile(
            diffusion_cls(
                cfg=self.cfg.diffusion,
                backbone_cfg=self.cfg.backbone,
                x_shape=self.x_shape,
                max_tokens=self.max_tokens,
                external_cond_dim=self.external_cond_dim,
                n_context_tokens=self.n_context_tokens,
            ),
            disable=not self.cfg.compile,
        )
        self.register_data_mean_std(self.cfg.data_mean, self.cfg.data_std)

    def configure_optimizers(self):

        transition_params = list(self.diffusion_model.parameters())

        optimizer_dynamics = torch.optim.AdamW(
            transition_params,
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
            betas=self.cfg.optimizer_beta,
        )

        lr_scheduler_config = {
            "scheduler": get_scheduler(
                optimizer=optimizer_dynamics,
                **self.cfg.lr_scheduler,
            ),
            "interval": "step",
            "frequency": 1,
        }

        return {
            "optimizer": optimizer_dynamics,
            "lr_scheduler": lr_scheduler_config,
        }

    # ---------------------------------------------------------------------
    # Length-related Properties and Utils
    # NOTE: "Frame" and "Token" should be distinguished carefully.
    # "Frame" refers to original unit of data loaded from dataset.
    # "Token" refers to the unit of data processed by the diffusion model.
    # The two differ when using a VAE for latent diffusion.
    # ---------------------------------------------------------------------

    def _n_frames_to_n_tokens(self, n_frames: int) -> int:
        """
        Converts the number of frames to the number of tokens.
        - Chunk-wise VideoVAE: 1st frame -> 1st token, then every self.temporal_downsampling_factor frames -> next token.
        - ImageVAE or Non-latent Diffusion: 1 token per frame.
        """
        return (n_frames - 1) // self.temporal_downsampling_factor + 1

    # ---------------------------------------------------------------------
    # NOTE: max_{frames, tokens} indicates the maximum number of frames/tokens
    # that the model can process within a single forward pass.
    # ---------------------------------------------------------------------

    @property
    def max_frames(self) -> int:
        return self.cfg.max_frames

    @property
    def max_tokens(self) -> int:
        return self._n_frames_to_n_tokens(self.max_frames)

    # ---------------------------------------------------------------------
    # NOTE: n_{frames, tokens} indicates the number of frames/tokens
    # that the model actually processes during training/validation.
    # During validation, it may be different from max_{frames, tokens},
    # ---------------------------------------------------------------------

    @property
    def n_context_frames(self) -> int:
        return self.cfg.context_frames

    @property
    def n_context_tokens(self) -> int:
        return self._n_frames_to_n_tokens(self.n_context_frames)

    # ---------------------------------------------------------------------
    # Data Preprocessing
    # ---------------------------------------------------------------------

    def on_after_batch_transfer(
        self, batch: Dict, dataloader_idx: int
    ) -> Tuple[
        Tensor, Tensor, Optional[Tensor], Tensor, Tensor, Optional[Dict[str, Tensor]]
    ]:
        """
        Preprocess the batch before training/validation.

        Args:
            batch (Dict): The batch of data. Contains "inputs" or "latents", (optional) "conditions", and "masks".
            dataloader_idx (int): The index of the dataloader.
        Returns:
            xs (Tensor, "B n_tokens *x_shape"): Tokens to be processed by the model.
            conditions (Optional[Tensor], "B n_tokens d"): External conditions for the tokens.
            masks (Tensor, "B n_tokens"): Masks for the tokens.
            gt_videos (Optional[Tensor], "B n_frames *x_shape"): Optional ground truth videos, used for validation in latent diffusion.
        """
        assert (
            not self.is_latent_diffusion
        ), "latent diffusion is not supported in dfot flow"

        # 1. Prepare xs (motion tracks)
        rgb = batch["rgb"]
        pixel_motion = batch["flow"]

        # Store original shape info for later use (especially for logging)
        self._data_has_views = rgb.ndim == 6
        if self._data_has_views:
            B, T, V, C, H, W = rgb.shape
            self._num_views = V
            # Flatten batch and view, keep time: [B,T,V,C,H,W] -> [(B*V),T,C,H,W]
            rgb = flatten_batch_view_dim(rgb)
            pixel_motion = flatten_batch_view_dim(pixel_motion)
        else:
            B, T, C, H, W = rgb.shape
            self._num_views = 1

        # Optionally collapse the time dimension into the batch dimension.
        # This is useful when the model is configured to process single frames
        # (max_frames == 1) but the dataset provides multiple frames per trajectory
        # (T > 1). In that case we treat each frame as an independent sample and
        # enlarge the effective batch size: (B, T, ...) -> (B*T, 1, ...).
        collapse_time_into_batch = self.max_frames == 1 and T > self.max_frames
        if collapse_time_into_batch:
            if self._data_has_views:
                # rgb, pixel_motion: [(B*V), T, C, H, W] -> [(B*V*T), 1, C, H, W]
                rgb = rearrange(rgb, "bv t c h w -> (bv t) 1 c h w")
                pixel_motion = rearrange(pixel_motion, "bv t c h w -> (bv t) 1 c h w")
            else:
                # rgb, pixel_motion: [B, T, C, H, W] -> [B*T, 1, C, H, W]
                rgb = rearrange(rgb, "b t c h w -> (b t) 1 c h w")
                pixel_motion = rearrange(pixel_motion, "b t c h w -> (b t) 1 c h w")

            B = rgb.shape[0]
            T = rgb.shape[1]

        # Zero pixel_motion for context frames when context_channel_noise is enabled.
        # This aligns with the diffusion model applying zero noise to those channels.
        ccn = getattr(self.cfg.diffusion, "context_channel_noise", None)
        if (
            ccn is not None
            and getattr(ccn, "enabled", False)
            and self.n_context_frames > 0
        ):
            pixel_motion[:, : self.n_context_frames] = 0.0

        # Keep time dimension for sequence-level diffusion by default:
        # xs shape is (batch, time, C, H, W); time T is preserved.
        # Concatenate RGB (first 3 channels) and pixel motion (last 2 channels).
        xs = torch.cat([rgb, pixel_motion], dim=2)
        xs = self._normalize_x(xs)
        xs_mask = torch.ones_like(xs[:, :, :1, :, :], dtype=torch.bool)

        # 2. No external conditions are used for the joint model
        conditions = None

        # 3. Prepare the masks
        if "masks" in batch:
            assert (
                not self.is_latent_video_vae
            ), "Masks should not be provided from the dataset when using VideoVAE."
        else:
            masks = torch.ones(*xs.shape[:2]).bool().to(self.device)

        # 4. Tracks for motion-track loss (when supervision includes "tracks")
        tracks = batch.get("tracks")
        if isinstance(tracks, list) and len(tracks) > 0:
            tracks = {k: torch.stack([t[k] for t in tracks], dim=0) for k in tracks[0]}

        # Use xs both as model input and as target for visualization
        return xs, xs_mask, conditions, masks, xs, tracks

    # ---------------------------------------------------------------------
    # Training
    # ---------------------------------------------------------------------

    def training_step(self, batch, batch_idx, namespace="training") -> STEP_OUTPUT:
        """Training step"""
        xs = batch[0]
        xs_mask = batch[1]
        conditions = batch[2]
        masks = batch[3]
        tracks = batch[5] if len(batch) > 5 else None

        noise_levels, masks = self._get_training_noise_levels(xs, masks)

        xs_pred, recon_loss_tensor = self.diffusion_model(
            xs,
            self._process_conditions(conditions),
            k=noise_levels,
        )

        # Reconstruction loss: total (all channels), RGB (0:3), flow (3:5) — log separately.
        loss_recon = self._reweight_loss(recon_loss_tensor, masks) * self.flow_loss_weight
        loss_rgb = self._reweight_loss(recon_loss_tensor[:, :, :3], masks) * self.flow_loss_weight
        loss_flow = self._reweight_loss(recon_loss_tensor[:, :, 3:5], masks) * self.flow_loss_weight

        # Motion track loss (sparse supervision on flow at track locations)
        track_loss = 0.0
        if "tracks" in self.supervision and tracks is not None:
            track_loss = self._track_loss(xs_pred, tracks) * self.track_loss_weight

        loss = loss_recon + track_loss

        if batch_idx % self.cfg.logging.loss_freq == 0:
            self.log(
                f"{namespace}/loss",
                loss,
                on_step=namespace == "training",
                on_epoch=namespace != "training",
                sync_dist=True,
            )
            self.log(
                f"{namespace}/loss_recon",
                loss_recon,
                on_step=namespace == "training",
                on_epoch=namespace != "training",
                sync_dist=True,
            )
            self.log(
                f"{namespace}/loss_rgb",
                loss_rgb,
                on_step=namespace == "training",
                on_epoch=namespace != "training",
                sync_dist=True,
            )
            self.log(
                f"{namespace}/loss_flow",
                loss_flow,
                on_step=namespace == "training",
                on_epoch=namespace != "training",
                sync_dist=True,
            )
            if "tracks" in self.supervision and tracks is not None:
                self.log(
                    f"{namespace}/loss_tracks",
                    track_loss,
                    on_step=namespace == "training",
                    on_epoch=namespace != "training",
                    sync_dist=True,
                )
            # --- Log sanity checks (xs only; no external conditions) ---
            for k, v in get_sanity_metrics({"xs": xs}).items():
                self.log(f"sanity/{k}", v)

        xs, xs_pred = map(self._unnormalize_x, (xs, xs_pred))

        output_dict = {
            "loss": loss,
            "xs_pred": xs_pred,
            "xs": xs,
        }

        return output_dict

    def on_before_optimizer_step(self, optimizer: Optimizer) -> None:
        if (
            self.cfg.logging.grad_norm_freq
            and self.global_step % self.cfg.logging.grad_norm_freq == 0
        ):
            log_data = {}

            # record the norm of the diffusion model
            norms_diffusion = grad_norm(self.diffusion_model, norm_type=2)
            norms_diffusion = {
                f"norms/diffusion/{k}": v for k, v in norms_diffusion.items()
            }
            log_data.update(norms_diffusion)

            self.log_dict(log_data)

    # ---------------------------------------------------------------------
    # Validation & Test
    # ---------------------------------------------------------------------

    @torch.no_grad()
    def validation_step(self, batch, batch_idx, namespace="validation") -> STEP_OUTPUT:
        """Validation step"""
        # 1. If running validation while training a model, directly evaluate
        # the denoising performance to detect overfitting, etc.
        # Logs the "denoising_vis" visualization as well as "validation/loss" metric.
        if self.trainer.state.fn == "FIT":
            self._eval_denoising(batch, batch_idx, namespace=namespace)

        self._eval_conditional_generation(batch, batch_idx, namespace=namespace)

    def on_validation_epoch_start(self) -> None:
        if self.cfg.logging.deterministic is not None:
            self.generator = torch.Generator(device=self.device).manual_seed(
                self.global_rank
                + self.trainer.world_size * self.cfg.logging.deterministic
            )

    def on_validation_epoch_end(self, namespace="validation") -> None:
        self.generator = None
        if self.is_latent_diffusion and not self.is_latent_online:
            self.vae = None
        self.num_logged_videos = 0

    def test_step(self, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        return self.validation_step(*args, **kwargs, namespace="test")

    def on_test_epoch_start(self) -> None:
        self.on_validation_epoch_start()

    def on_test_epoch_end(self) -> None:
        self.on_validation_epoch_end(namespace="test")

    # ---------------------------------------------------------------------
    # Denoising Evaluation
    # ---------------------------------------------------------------------

    def _eval_denoising(self, batch, batch_idx, namespace="training") -> None:
        assert not self.is_latent_diffusion, "Latent diffusion not supported."

        """Evaluate the denoising performance during training."""
        xs = batch[0]
        xs_mask = batch[1]
        conditions = batch[2]
        masks = batch[3]
        gt_videos = batch[4]
        tracks = batch[5] if len(batch) > 5 else None

        xs = xs[:, : self.max_tokens]
        masks = masks[:, : self.max_tokens]

        # update batch variable after applying masks (keep 6-tuple for training_step)
        batch = (xs, xs_mask, conditions, masks, gt_videos, tracks)
        output = self.training_step(batch, batch_idx, namespace=namespace)

        gt_xs = output["xs"]
        recon_xs = output["xs_pred"]

        if recon_xs.shape[1] < gt_xs.shape[1]:
            recon_xs = F.pad(
                recon_xs,
                (0, 0, 0, 0, 0, 0, 0, gt_xs.shape[1] - recon_xs.shape[1], 0, 0),
            )

        # Skip logging unless rank-0 and logger available
        if not (
            is_rank_zero
            and self.logger
            and self.num_logged_videos < self.logging.max_num_videos
        ):
            return

        num_videos_to_log = min(
            self.logging.max_num_videos - self.num_logged_videos,
            gt_xs.shape[0],
        )

        # Visualize xs:
        #   - First 3 channels of pred_xs and gt_xs as RGB
        #   - Last 2 channels of pred_xs and gt_xs as optical flow
        self._log_xs_visualizations(
            recon_xs,
            gt_xs,
            num_videos=num_videos_to_log,
            step=self.global_step,
            namespace_prefix="denoising",
        )

        # free memory and empty cache
        del gt_xs, recon_xs, conditions, xs_mask, gt_videos
        torch.cuda.empty_cache()

    # -------------------------
    # Helper methods
    # -------------------------

    def _split_rgb_and_flow(self, xs: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Split concatenated xs into RGB and optical flow.
        Assumes xs shape (B, T, C, H, W) with first 3 channels RGB and last 2 channels flow.
        """
        assert xs.shape[2] >= 5, "Expected at least 5 channels in xs (3 RGB + 2 flow)."
        rgb = xs[:, :, :3, ...]
        flow = xs[:, :, 3:5, ...]
        return rgb, flow

    def _track_loss(
        self,
        pred_xs: Tensor,
        tracks: Dict[str, Tensor],
    ) -> Tensor:
        """
        Sparse supervision using motion tracks: index predicted optical flow
        (channels 3:5 of pred_xs) at track pixel coordinates and compare to gt displacement.
        pred_xs: (B, T, C, H, W) or (B*V, T, C, H, W) with C >= 5.
        tracks: dict with "idx_src", "disp", "valid" (and optionally "xy_src").
        """
        idx = tracks["idx_src"]
        disp = tracks["disp"]
        valid = tracks["valid"]

        # Flatten time (and view) so each (batch, time) or (batch, time, view) is one sample
        if pred_xs.ndim != 5:
            raise ValueError(f"Expected pred_xs ndim 5, got {pred_xs.ndim}")
        has_views = getattr(self, "_data_has_views", False) and idx.ndim == 4

        if has_views:
            # pred_xs: (B*V, T, C, H, W); flatten to (B*V*T, C, H, W)
            pred_flat = rearrange(pred_xs, "bv t c h w -> (bv t) c h w")
            # tracks: (B, T, V, N) or disp (B, T, V, N, 2) -> align to (B*V*T, ...)
            # Use "..." to handle disp's trailing dim (dx, dy) per track point
            idx = rearrange(idx, "b t v n -> b v t n")
            idx = rearrange(idx, "b v t n -> (b v) t n")
            idx = flatten_time_dim(idx)
            disp = rearrange(disp, "b t v ... -> b v t ...")
            disp = rearrange(disp, "b v t ... -> (b v) t ...")
            disp = flatten_time_dim(disp)
            valid = rearrange(valid, "b t v n -> b v t n")
            valid = rearrange(valid, "b v t n -> (b v) t n")
            valid = flatten_time_dim(valid)
        else:
            # pred_xs: (B, T, C, H, W) -> (B*T, C, H, W)
            pred_flat = flatten_time_dim(pred_xs)
            if idx.ndim == 3:  # (B, T, N)
                idx = flatten_time_dim(idx)
                disp = flatten_time_dim(disp)
                valid = flatten_time_dim(valid)
            elif idx.ndim == 2:  # (T, N) – single batch, pred_flat is (T, C, H, W)
                pass  # idx, disp, valid stay (T, N)
            else:
                raise ValueError(f"Unexpected tracks idx_src shape: {idx.shape}")

        # Predicted flow at each (b,t): (N_flat, 2, H, W) -> (N_flat, H, W, 2)
        flow_pred = pred_flat[:, 3:5, ...]
        flow_pred = rearrange(flow_pred, "n c h w -> n h w c")
        flow_hw = flow_pred.shape[1] * flow_pred.shape[2]
        flow_flat = flow_pred.reshape(flow_pred.shape[0], -1, 2)

        # Clamp indices to avoid out-of-bounds
        pixel_selector_safe = idx.clamp(0, flow_hw - 1)
        pred_disp = torch.gather(
            flow_flat,
            dim=1,
            index=pixel_selector_safe.unsqueeze(-1).long().expand(-1, -1, 2),
        )

        # Normalize gt disp to same space as pred (pred_xs is in normalized space)
        flow_mean = self.data_mean.flatten()[3:5].to(disp.device)
        flow_std = self.data_std.flatten()[3:5].to(disp.device)
        disp_norm = (disp - flow_mean) / (flow_std + 1e-8)

        loss = F.mse_loss(
            pred_disp[valid > 0],
            disp_norm[valid > 0],
        )
        return loss

    def _log_xs_visualizations(
        self,
        pred_xs: Tensor,
        gt_xs: Tensor,
        num_videos: int,
        step: int,
        namespace_prefix: str,
        fps: int = 5,
    ) -> None:
        """
        Visualize xs by:
          - first 3 channels as RGB
          - last 2 channels as optical flow
        """
        from torchvision.utils import flow_to_image

        pred_xs = pred_xs[:num_videos]
        gt_xs = gt_xs[:num_videos]

        # Split into RGB and flow
        pred_rgb, pred_flow = self._split_rgb_and_flow(pred_xs)
        gt_rgb, gt_flow = self._split_rgb_and_flow(gt_xs)

        # Log RGB reconstruction
        log_video(
            pred_rgb.detach().cpu(),
            gt_rgb.detach().cpu(),
            step=step,
            namespace=f"{namespace_prefix}/rgb",
            logger=self.logger.experiment,
            indent=self.num_logged_videos,
            captions="pred_rgb | gt_rgb",
            fps=fps,
        )

        # Visualize optical flow as RGB images
        vis_pred_flow = (
            rearrange(
                flow_to_image(rearrange(pred_flow, "b t c h w -> (b t) c h w").cpu()),
                "(b t) c h w -> b t c h w",
                b=num_videos,
            )
            / 255.0
        )
        vis_gt_flow = (
            rearrange(
                flow_to_image(rearrange(gt_flow, "b t c h w -> (b t) c h w").cpu()),
                "(b t) c h w -> b t c h w",
                b=num_videos,
            )
            / 255.0
        )

        log_video(
            vis_pred_flow.cpu(),
            vis_gt_flow.cpu(),
            step=step,
            namespace=f"{namespace_prefix}/flow",
            logger=self.logger.experiment,
            indent=self.num_logged_videos,
            captions="pred_flow | gt_flow",
            fps=fps,
        )

    # ---------------------------------------------------------------------
    # evalaute conditional generation
    # ---------------------------------------------------------------------

    def _eval_conditional_generation(self, batch, batch_idx, namespace="validation"):
        assert not self.is_latent_diffusion, "Latent diffusion not supported."

        """Evaluate the denoising performance during training."""
        gt_xs = batch[0]
        xs_mask = batch[1]
        conditions = batch[2]
        masks = batch[3]
        gt_videos = batch[4]

        gt_xs = gt_xs[:, : self.max_tokens]
        masks = masks[:, : self.max_tokens]

        # Sample sequence conditioned only on the context frames in gt_xs
        batch_size = gt_xs.shape[0]
        length = gt_xs.shape[1]
        context = gt_xs
        context_mask = torch.zeros(
            batch_size, length, dtype=torch.long, device=self.device
        )
        context_mask[:, : self.n_context_tokens] = 1

        with torch.no_grad():
            pred_xs, record = self._sample_sequence(
                batch_size=batch_size,
                length=length,
                context=context,
                context_mask=context_mask,
            )

        # unnormalize
        gt_xs, pred_xs = map(self._unnormalize_x, (gt_xs, pred_xs))
        num_videos_to_log = min(
            self.logging.max_num_videos - self.num_logged_videos,
            pred_xs.shape[0],
        )

        # Visualize xs:
        #   - First 3 channels of pred_xs and gt_xs as RGB
        #   - Last 2 channels of pred_xs and gt_xs as optical flow
        self._log_xs_visualizations(
            pred_xs,
            gt_xs,
            num_videos=num_videos_to_log,
            step=self.global_step,
            namespace_prefix="conditional_generation",
        )

        del pred_xs, gt_xs, gt_videos, xs_mask, conditions
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------------
    # Sampling
    # ---------------------------------------------------------------------

    # ---------------------------------------------------------------------
    # Data Preprocessing Utils
    # ---------------------------------------------------------------------

    # @torch.no_grad()
    # @torch.enable_grad()
    def _process_conditions(
        self,
        conditions: Optional[Tensor],
        noise_levels: Optional[Tensor] = None,
    ) -> Optional[Tensor]:
        """
        Post-process the conditions before feeding them to the model.
        For example, conditions that should be computed relatively (e.g. relative poses)
        should be processed here instead of the dataset.

        Args:
            conditions (Optional[Tensor], "B T ..."): The external conditions for the video.
            noise_levels (Optional[Tensor], "B T"): Current noise levels for each token during sampling
        """

        # if conditions is None:
        #     return conditions
        # match self.cfg.external_cond_processing:
        #     case "mask_first":
        #         mask = torch.ones_like(conditions)
        #         mask[:, :1, : self.external_cond_dim] = 0
        #         return conditions * mask
        #     case _:
        #         raise NotImplementedError(
        #             f"External condition processing {self.cfg.external_cond_processing} is not implemented."
        #         )

        # conditions: B T C H W -> (B T) C H W

        # print("a")
        # return None

        # batch, time = conditions.shape[:2]
        # conditions = rearrange(conditions, "b t ... -> (b t) ...")
        # conditions = self.image_encoder(conditions)
        # conditions = rearrange(conditions, "(b t) ... -> b t ...", b=batch, t=time)

        return conditions

    # ---------------------------------------------------------------------
    # Training Utils
    # ---------------------------------------------------------------------

    def _get_training_noise_levels(
        self, xs: Tensor, masks: Tensor = None
    ) -> Tuple[Tensor, Tensor]:
        """Generate random noise levels for training."""
        batch_size, n_tokens, *_ = xs.shape

        # random function different for continuous and discrete diffusion
        rand_fn = partial(
            *(
                (torch.rand,)
                if self.cfg.diffusion.is_continuous
                else (torch.randint, 0, self.timesteps)
            ),
            device=xs.device,
            generator=self.generator,
        )

        # baseline training (SD: fixed_context, BD: variable_context)
        context_mask = None
        if self.cfg.variable_context.enabled:
            assert (
                not self.cfg.fixed_context.enabled
            ), "Cannot use both fixed and variable context"
            context_mask = bernoulli_tensor(
                (batch_size, n_tokens),
                self.cfg.variable_context.prob,
                device=self.device,
                generator=self.generator,
            ).bool()
        elif self.cfg.fixed_context.enabled:
            context_indices = self.cfg.fixed_context.indices or list(
                range(self.n_context_tokens)
            )
            context_mask = torch.zeros(
                (batch_size, n_tokens), dtype=torch.bool, device=xs.device
            )
            context_mask[:, context_indices] = True

        match self.cfg.noise_level:
            case "random_independent":  # independent noise levels (Diffusion Forcing)
                noise_levels = rand_fn((batch_size, n_tokens))
            case "random_uniform":  # uniform noise levels (Typical Video Diffusion)
                noise_levels = rand_fn((batch_size, 1)).repeat(1, n_tokens)

        if self.cfg.uniform_future.enabled:  # simplified training (Appendix A.5)
            noise_levels[:, self.n_context_tokens :] = rand_fn((batch_size, 1)).repeat(
                1, n_tokens - self.n_context_tokens
            )

        # treat frames that are not available as "full noise"
        noise_levels = torch.where(
            reduce(masks.bool(), "b t ... -> b t", torch.any),
            noise_levels,
            torch.full_like(
                noise_levels,
                1 if self.cfg.diffusion.is_continuous else self.timesteps - 1,
            ),
        )

        if context_mask is not None:
            # binary dropout training to enable guidance
            dropout = (
                (
                    self.cfg.variable_context
                    if self.cfg.variable_context.enabled
                    else self.cfg.fixed_context
                ).dropout
                if self.trainer.training
                else 0.0
            )
            context_noise_levels = bernoulli_tensor(
                (batch_size, 1),
                dropout,
                device=xs.device,
                generator=self.generator,
            )
            if not self.cfg.diffusion.is_continuous:
                context_noise_levels = context_noise_levels.long() * (
                    self.timesteps - 1
                )
            noise_levels = torch.where(context_mask, context_noise_levels, noise_levels)

            # modify masks to exclude context frames from loss computation
            context_mask = rearrange(
                context_mask, "b t -> b t" + " 1" * len(masks.shape[2:])
            )
            masks = torch.where(context_mask, False, masks)

        return noise_levels, masks

    def _reweight_loss(self, loss, weight=None):
        if weight is not None:
            expand_dim = len(loss.shape) - len(weight.shape)
            weight = rearrange(
                weight,
                "... -> ..." + " 1" * expand_dim,
            )
            loss = loss * weight

        return loss.mean()

    # ---------------------------------------------------------------------
    # Sampling Utils
    # ---------------------------------------------------------------------

    def _generate_scheduling_matrix(
        self,
        horizon: int,
        padding: int = 0,
    ):
        match self.cfg.scheduling_matrix:
            case "full_sequence":
                scheduling_matrix = np.arange(self.sampling_timesteps, -1, -1)[
                    :, None
                ].repeat(horizon, axis=1)
            case "autoregressive":
                scheduling_matrix = self._generate_pyramid_scheduling_matrix(
                    horizon, self.sampling_timesteps
                )

        scheduling_matrix = torch.from_numpy(scheduling_matrix).long()

        scheduling_matrix = self.diffusion_model.ddim_idx_to_noise_level(
            scheduling_matrix
        )

        # paded entries are labeled as pure noise
        scheduling_matrix = F.pad(
            scheduling_matrix, (0, padding, 0, 0), value=self.timesteps - 1
        )

        return scheduling_matrix

    def _extend_x_dim(self, x: torch.Tensor) -> torch.Tensor:
        """Extend the tensor by adding dimensions at the end to match x_stacked_shape."""
        return rearrange(x, "... -> ..." + " 1" * len(self.x_shape))

    def _sample_sequence(
        self,
        batch_size: int,
        length: Optional[int] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        conditions: Optional[torch.Tensor] = None,
        guidance_fn: Optional[Callable] = None,
        reconstruction_guidance: float = 0.0,
        history_guidance: Optional[HistoryGuidance] = None,
        return_all: bool = False,
        pbar: Optional[tqdm] = None,
        x_shape: Optional[Tuple[int, ...]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        The unified sampling method, with length up to maximum token size.
        context of length can be provided along with a mask to achieve conditioning.

        Args
        ----
        batch_size: int
            Batch size of the sampling process
        length: Optional[int]
            Number of frames in sampled sequence
            If None, fall back to length of context, and then fall back to `self.max_tokens`
        context: Optional[torch.Tensor], Shape (batch_size, length, *self.x_shape)
            Context tokens to condition on. Assumed to be same across batch.
            Tokens that are specified as context by `context_mask` will be used for conditioning,
            and the rest will be discarded.
        context_mask: Optional[torch.Tensor], Shape (batch_size, length)
            Mask for context
            0 = To be generated, 1 = Ground truth context, 2 = Generated context
            Some sampling logic may discriminate between ground truth and generated context.
        conditions: Optional[torch.Tensor], Shape (batch_size, length (causal) or self.max_tokens (noncausal), ...)
            Unprocessed external conditions for sampling
        guidance_fn: Optional[Callable]
            Guidance function for sampling
        history_guidance: Optional[HistoryGuidance]
            History guidance object that handles compositional generation
        return_all: bool
            Whether to return all steps of the sampling process
        Returns
        -------
        xs_pred: torch.Tensor, Shape (batch_size, length, *self.x_shape)
            Complete sequence containing context and generated tokens
        record: Optional[torch.Tensor], Shape (num_steps, batch_size, length, *self.x_shape)
            All recorded intermediate results during the sampling process
        """
        if x_shape is None:
            x_shape = self.x_shape

        if length is None:
            length = self.max_tokens if context is None else context.shape[1]
        if length > self.max_tokens:
            raise ValueError(
                f"length is expected to <={self.max_tokens}, got {length}."
            )

        if context is not None:
            if context_mask is None:
                raise ValueError("context_mask must be provided if context is given.")
            if context.shape[0] != batch_size:
                raise ValueError(
                    f"context batch size is expected to be {batch_size} but got {context.shape[0]}."
                )
            if context.shape[1] != length:
                raise ValueError(
                    f"context length is expected to be {length} but got {context.shape[1]}."
                )
            if tuple(context.shape[2:]) != tuple(x_shape):
                raise ValueError(
                    f"context shape not compatible with x_stacked_shape {x_shape}."
                )

        if context_mask is not None:
            if context is None:
                raise ValueError("context must be provided if context_mask is given. ")
            if context.shape[:2] != context_mask.shape:
                raise ValueError("context and context_mask must have the same shape.")

        if conditions is not None:
            if self.use_causal_mask and conditions.shape[1] != length:
                raise ValueError(
                    f"for causal models, conditions length is expected to be {length}, got {conditions.shape[1]}."
                )
            elif not self.use_causal_mask and conditions.shape[1] != self.max_tokens:
                raise ValueError(
                    f"for noncausal models, conditions length is expected to be {self.max_tokens}, got {conditions.shape[1]}."
                )

        horizon = length if self.use_causal_mask else self.max_tokens
        padding = horizon - length
        # create initial xs_pred with noise
        xs_pred = torch.randn(
            (batch_size, horizon, *x_shape),
            device=self.device,
            generator=self.generator,
        )
        xs_pred = torch.clamp(xs_pred, -self.clip_noise, self.clip_noise)

        if context is None:
            # create empty context and zero context mask
            context = torch.zeros_like(xs_pred)
            context_mask = torch.zeros(
                (batch_size, horizon), dtype=torch.long, device=self.device
            )

        elif padding > 0:
            # pad context and context mask to reach horizon
            context_pad = torch.zeros(
                (batch_size, padding, *x_shape), device=self.device
            )
            # NOTE: In context mask, -1 = padding, 0 = to be generated, 1 = GT context, 2 = generated context
            context_mask_pad = -torch.ones(
                (batch_size, padding), dtype=torch.long, device=self.device
            )
            context = torch.cat([context, context_pad], 1)
            context_mask = torch.cat([context_mask, context_mask_pad], 1)

        if history_guidance is None:
            # by default, use conditional sampling
            history_guidance = HistoryGuidance.conditional(
                timesteps=self.timesteps,
            )

        # replace xs_pred's context frames with context
        xs_pred = torch.where(self._extend_x_dim(context_mask) >= 1, context, xs_pred)

        # generate scheduling matrix
        scheduling_matrix = self._generate_scheduling_matrix(
            horizon - padding,
            padding,
        )
        scheduling_matrix = scheduling_matrix.to(self.device)
        scheduling_matrix = repeat(scheduling_matrix, "m t -> m b t", b=batch_size)
        # fill context tokens' noise levels as -1 in scheduling matrix
        if not self.is_full_sequence:
            scheduling_matrix = torch.where(
                context_mask[None] >= 1, -1, scheduling_matrix
            )

        # prune scheduling matrix to remove identical adjacent rows
        diff = scheduling_matrix[1:] - scheduling_matrix[:-1]
        skip = torch.argmax((~reduce(diff == 0, "m b t -> m", torch.all)).float())
        scheduling_matrix = scheduling_matrix[skip:]

        record = [] if return_all else None

        if pbar is None:
            pbar = tqdm(
                total=scheduling_matrix.shape[0] - 1,
                initial=0,
                desc="Sampling with DFoT",
                leave=False,
                disable=True,
            )

        for m in range(scheduling_matrix.shape[0] - 1):
            from_noise_levels = scheduling_matrix[m]
            to_noise_levels = scheduling_matrix[m + 1]

            # update context mask by changing 0 -> 2 for fully generated tokens
            context_mask = torch.where(
                torch.logical_and(context_mask == 0, from_noise_levels == -1),
                2,
                context_mask,
            )

            # create a backup with all context tokens unmodified
            xs_pred_prev = xs_pred.clone()
            if return_all:
                record.append(xs_pred.clone())

            conditions_mask = None
            with history_guidance(context_mask) as history_guidance_manager:
                nfe = history_guidance_manager.nfe
                pbar.set_postfix(NFE=nfe)
                xs_pred, from_noise_levels, to_noise_levels, conditions_mask = (
                    history_guidance_manager.prepare(
                        xs_pred,
                        from_noise_levels,
                        to_noise_levels,
                        replacement_fn=self.diffusion_model.q_sample,
                        replacement_only=self.is_full_sequence,
                    )
                )

                if reconstruction_guidance > 0:

                    def composed_guidance_fn(
                        xk: torch.Tensor,
                        pred_x0: torch.Tensor,
                        alpha_cumprod: torch.Tensor,
                    ) -> torch.Tensor:
                        loss = (
                            F.mse_loss(pred_x0, context, reduction="none")
                            * alpha_cumprod.sqrt()
                        )
                        _context_mask = rearrange(
                            context_mask.bool(),
                            "b t -> b t" + " 1" * len(x_shape),
                        )
                        # scale inversely proportional to the number of context frames
                        loss = torch.sum(
                            loss
                            * _context_mask
                            / _context_mask.sum(dim=1, keepdim=True).clamp(min=1),
                        )
                        likelihood = -reconstruction_guidance * 0.5 * loss
                        return likelihood

                else:
                    composed_guidance_fn = guidance_fn

                # update xs_pred by DDIM or DDPM sampling
                xs_pred = self.diffusion_model.sample_step(
                    xs_pred,
                    from_noise_levels,
                    to_noise_levels,
                    self._process_conditions(
                        (
                            repeat(
                                conditions,
                                "b ... -> (b nfe) ...",
                                nfe=nfe,
                            ).clone()
                            if conditions is not None
                            else None
                        ),
                        from_noise_levels,
                    ),
                    conditions_mask,
                    guidance_fn=composed_guidance_fn,
                )

                xs_pred = history_guidance_manager.compose(xs_pred)

            # only replace the tokens being generated (revert context tokens)
            xs_pred = torch.where(
                self._extend_x_dim(context_mask) == 0, xs_pred, xs_pred_prev
            )
            pbar.update(1)

        if return_all:
            record.append(xs_pred.clone())
            record = torch.stack(record)
        if padding > 0:
            xs_pred = xs_pred[:, :-padding]
            record = record[:, :, :-padding] if return_all else None

        return xs_pred, record

    # ---------------------------------------------------------------------
    # Normalization Utils
    # ---------------------------------------------------------------------

    def _normalize_x(self, xs):
        shape = [1] * (xs.ndim - self.data_mean.ndim) + list(self.data_mean.shape)
        mean = self.data_mean.reshape(shape)
        std = self.data_std.reshape(shape)

        return (xs - mean) / std

    def _unnormalize_x(self, xs):
        shape = [1] * (xs.ndim - self.data_mean.ndim) + list(self.data_mean.shape)
        mean = self.data_mean.reshape(shape)
        std = self.data_std.reshape(shape)
        return xs * std + mean

    # ---------------------------------------------------------------------
    # Checkpoint Utils
    # ---------------------------------------------------------------------

    def _uncompile_checkpoint(self, checkpoint: Dict[str, Any]):
        """Converts the state_dict if self.diffusion_model is compiled, to uncompiled."""
        if self.cfg.compile:
            checkpoint["state_dict"] = {
                k.replace("diffusion_model._orig_mod.", "diffusion_model."): v
                for k, v in checkpoint["state_dict"].items()
            }

    def _compile_checkpoint(self, checkpoint: Dict[str, Any]):
        """Converts the state_dict to the format expected by the compiled model."""
        if self.cfg.compile:
            checkpoint["state_dict"] = {
                k.replace("diffusion_model.", "diffusion_model._orig_mod."): v
                for k, v in checkpoint["state_dict"].items()
            }

    def _should_include_in_checkpoint(self, key: str) -> bool:
        return key.startswith("diffusion_model.model") or key.startswith(
            "diffusion_model._orig_mod.model"
        )

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        # 1. (Optionally) uncompile the model's state_dict before saving
        self._uncompile_checkpoint(checkpoint)
        # 2. Only save the meaningful keys defined by self._should_include_in_checkpoint
        # by default, only the model's state_dict is saved and metrics & registered buffes (e.g. diffusion schedule) are not discarded
        state_dict = checkpoint["state_dict"]
        for key in list(state_dict.keys()):
            if not self._should_include_in_checkpoint(key):
                del state_dict[key]

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        # 1. (Optionally) compile the model's state_dict before loading
        self._compile_checkpoint(checkpoint)
        # 2. (Optionally) swap the state_dict of the model with the EMA weights for inference
        super().on_load_checkpoint(checkpoint)
        # 3. (Optionally) reset the optimizer states - for fresh finetuning or resuming training
        if self.cfg.checkpoint.reset_optimizer:
            checkpoint["optimizer_states"] = []

        # 4. Rewrite the state_dict of the checkpoint, only leaving meaningful keys
        # defined by self._should_include_in_checkpoint
        # also print out warnings when the checkpoint does not exactly match the expected format

        new_state_dict = {}
        for key, value in self.state_dict().items():
            if (
                self._should_include_in_checkpoint(key)
                and key in checkpoint["state_dict"]
            ):
                new_state_dict[key] = checkpoint["state_dict"][key]
            else:
                new_state_dict[key] = value

        # print keys that are ignored from the checkpoint
        ignored_keys = [
            key
            for key in checkpoint["state_dict"].keys()
            if not self._should_include_in_checkpoint(key)
        ]
        if ignored_keys:
            rank_zero_print(
                cyan("The following keys are ignored from the checkpoint:"),
                ignored_keys,
            )
        # print keys that are not found in the checkpoint
        missing_keys = [
            key
            for key in self.state_dict().keys()
            if self._should_include_in_checkpoint(key)
            and key not in checkpoint["state_dict"]
        ]
        if missing_keys:
            rank_zero_print(
                cyan("The following keys are not found in the checkpoint:"),
                missing_keys,
            )
            if self.cfg.checkpoint.strict:
                raise ValueError(
                    "Thus, the checkpoint cannot be loaded. To ignore this error, turn off strict checkpoint loading by setting `algorithm.checkpoint.strict=False`."
                )
            else:
                rank_zero_print(
                    cyan(
                        "Strict checkpoint loading is turned off, so using the initialized value for the missing keys."
                    )
                )
        checkpoint["state_dict"] = new_state_dict

    def _load_ema_weights_to_state_dict(self, checkpoint: Dict[str, Any]) -> None:
        if (
            checkpoint.get("pretrained_ema", False)
            and len(checkpoint["optimizer_states"]) == 0
        ):
            # NOTE: for lightweight EMA-only ckpts for releasing pretrained models,
            # we already have EMA weights in the state_dict
            return
        ema_weights = checkpoint["optimizer_states"][0]["ema"]
        parameter_keys = [
            "diffusion_model." + k for k, _ in self.diffusion_model.named_parameters()
        ]
        assert len(parameter_keys) == len(
            ema_weights
        ), "Number of original weights and EMA weights do not match."
        for key, weight in zip(parameter_keys, ema_weights):
            checkpoint["state_dict"][key] = weight

    # ---------------------------------------------------------------------
    # Config Utils
    # ---------------------------------------------------------------------

    def check_video_vae_compatibility(self, cfg: DictConfig):
        """
        Check if the configuration is compatible with VideoVAE.
        Currently, it is not compatible with many functionalities, due to complicated shape/length changes.
        """
        assert (
            cfg.latent.type == "online"
        ), "Latents must be processed online when using VideoVAE."
        assert (
            cfg.external_cond_dim == 0
        ), "External conditions are not supported yet when using VideoVAE."
