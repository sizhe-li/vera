import logging
import gc
import time
import torch
import numpy as np
import torch.distributed as dist
from einops import rearrange
from vera.training.tasks.wan.base import BasePytorchAlgo
from transformers import get_scheduler

from vera.models.wan.runtime_t2v import WanTextToVideoRuntimeMixin
from vera.training.tasks.wan.flow_panels import (
    add_red_border,
    pad_temporal,
    build_pred_flow_panel,
    build_gt_flow_panel,
)

# Re-exported for the serving scripts and the previous import path.
from vera.models.loading import load_checkpoint_weights_only as _load_checkpoint_weights_only  # noqa: F401


class WanTextToVideo(WanTextToVideoRuntimeMixin, BasePytorchAlgo):
    """
    Main class for WanTextToVideo
    """

    def __init__(self, cfg):
        self._loss_buffer = []
        self._loss_log_interval = cfg.logging.get("loss_smooth_interval", 10)
        super().__init__(cfg)

    def on_load_checkpoint(self, checkpoint):
        if self.text_encoder is None and "state_dict" in checkpoint:
            checkpoint["state_dict"] = {
                k: v
                for k, v in checkpoint["state_dict"].items()
                if not k.startswith("text_encoder.")
            }

    @torch.no_grad()
    def prepare_embeds(self, batch):
        videos = batch["videos"]
        batch_size, t_pix, _, h, w = videos.shape

        if self.M is None and t_pix != self.n_frames:
            raise ValueError(f"Number of frames in videos must be {self.n_frames}")
        if h != self.height or w != self.width:
            raise ValueError(
                f"Height and width of videos must be {self.height} and {self.width}"
            )

        # Text embeddings
        if self.skip_text_encoder:
            prompt_embeds = [
                torch.zeros(
                    1,
                    self.cfg.text_encoder.text_dim,
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(batch_size)
            ]
        elif not self.cfg.load_prompt_embed:
            prompt_embeds = self.encode_text(batch["prompts"])
        else:
            prompt_embeds = batch["prompt_embeds"].to(self.dtype)
            prompt_embed_len = batch["prompt_embed_len"]
            prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, prompt_embed_len)]

        if self.M is not None:
            video_lat, K = self._sample_and_encode_window(batch, batch_size, t_pix)
            batch["K"] = K
        else:
            if "video_latents" in batch and batch["video_latents"] is not None:
                video_lat = batch["video_latents"].to(self.device)
            else:
                video_lat = self.encode_video(
                    rearrange(videos, "b t c h w -> b c t h w")
                )
            batch["K"] = 0

        batch["prompt_embeds"] = prompt_embeds
        batch["video_lat"] = video_lat
        batch["image_embeds"] = None
        batch["clip_embeds"] = None

        return batch

    def _sample_and_encode_window(self, batch, batch_size, t_pix):
        """Sample a K+M latent window per batch and encode only that sub-clip.

        For the WAN CausalVAE with temporal stride s, latent frame k maps to:
          - k == 0: pixel frame 0
          - k > 0: pixel frames [(k-1)*s + 1, k*s]

        So for a window of K+M latents starting at lat_start, the corresponding
        pixel sub-clip starts at pix_start = 0 if lat_start == 0 else (lat_start-1)*s+1
        and spans n_pix = 1 + (K+M-1)*s frames.  Encoding this sub-clip is equivalent
        to encoding the full video and slicing latents, as long as training and inference
        use the same convention (each context window is encoded independently).

        Returns:
            video_lat: [B, C, K+M, H_lat, W_lat]
            K: int
        """
        M, N = self.M, self.N
        stride = self.vae_stride[0]
        videos = batch["videos"]
        has_precomputed = (
            "video_latents" in batch and batch["video_latents"] is not None
        )

        if "src_n_frames" in batch:
            src_n = batch["src_n_frames"].cpu().numpy().astype(int)
            if has_precomputed:
                content_pix = src_n
                max_lat_total = batch["video_latents"].shape[2]
            else:
                content_pix = np.minimum(src_n, t_pix)
                max_lat_total = 1 + (t_pix - 1) // stride
            content_lens_lat = np.minimum(
                1 + (content_pix - 1) // stride, max_lat_total
            )
        else:
            total_lat = (
                batch["video_latents"].shape[2]
                if has_precomputed
                else 1 + (t_pix - 1) // stride
            )
            content_lens_lat = np.full(batch_size, total_lat, dtype=int)

        # 50% chance K = max_K (full context), 50% chance K ~ Uniform(1, max_K-1).
        min_content = int(content_lens_lat.min())
        max_K = min(N, min_content - M)
        if max_K <= 1:
            K = 1
        elif np.random.rand() < 0.5:
            K = max_K
        else:
            K = np.random.randint(1, max_K)

        lat_starts = [
            int(np.random.randint(0, max(int(content_lens_lat[bi]) - K - M, 0) + 1))
            for bi in range(batch_size)
        ]

        if has_precomputed:
            video_lat_full = batch["video_latents"].to(self.device)
            sub_lats = [
                video_lat_full[bi : bi + 1, :, lat_starts[bi] : lat_starts[bi] + K + M]
                for bi in range(batch_size)
            ]
            video_lat = torch.cat(sub_lats, dim=0)
        else:
            n_pix_window = 1 + (K + M - 1) * stride
            sub_videos = []
            for bi in range(batch_size):
                lat_start = lat_starts[bi]
                pix_start = 0 if lat_start == 0 else (lat_start - 1) * stride + 1
                sub_videos.append(
                    videos[bi : bi + 1, pix_start : pix_start + n_pix_window]
                )
            sub_videos = torch.cat(sub_videos, dim=0)
            video_lat = self.encode_video(
                rearrange(sub_videos, "b t c h w -> b c t h w")
            )

        return video_lat, K

    def add_training_noise(self, video_lat, K):
        """Apply continuous diffusion-forcing noise to a pre-sliced K+M latent window.

        Window sampling (K, lat_start) is done earlier in _sample_and_encode_window,
        so video_lat is already [B, C, K+M, H, W].

        Context frames ([:K]) share one noise level per sample, independent of the
        future. Future frames ([K:]) share a separate noise level per sample.
        `clean_hist_prob` may zero-out the first context frame's noise level.

        Returns:
            noisy_lat: [B, C, K+M, H, W]
            noise: [B, C, K+M, H, W]
            t: [B, K+M] in [0, num_train_timesteps]
        """
        b = video_lat.shape[0]
        M = self.M
        device = video_lat.device

        noise = torch.randn_like(video_lat)

        t = torch.zeros(b, K + M, device=device, dtype=torch.float32)
        context_t = torch.rand(b, device=device)
        t[:, :K] = context_t.unsqueeze(1).expand(-1, K)
        if K > 0 and np.random.rand() < self.diffusion_forcing.clean_hist_prob:
            t[:, 0] = 0.0
        future_t = torch.rand(b, device=device)
        t[:, K:] = future_t.unsqueeze(1).expand(-1, M)

        # Apply shift: t_shifted = t * shift / (1 + (shift - 1) * t)
        t_shifted = t * self.sample_shift / (1 + (self.sample_shift - 1) * t)
        t_expanded = (
            t_shifted.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
        )  # [B, 1, K+M, 1, 1]

        noisy_lat = video_lat * (1.0 - t_expanded) + noise * t_expanded
        t_out = t_shifted * self.num_train_timesteps

        return noisy_lat, noise, t_out

    def configure_optimizers(self):
        # Main optimizer: WAN model + VAE (lr=0) — managed by Lightning/FSDP
        param_groups = [
            {"params": self.model.parameters(), "lr": self.cfg.lr},
            {"params": self.vae.parameters(), "lr": 0},
        ]
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=self.cfg.weight_decay,
            betas=self.cfg.betas,
        )
        lr_scheduler_config = {
            "scheduler": get_scheduler(
                optimizer=optimizer,
                **self.cfg.lr_scheduler,
            ),
            "interval": "step",
            "frequency": 1,
        }

        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler_config,
        }


    def _log_rank_zero(self, name, value, **kwargs):
        """Log only on rank 0 to avoid distributed collectives in hot paths.

        This is intentionally non-sync by default so it can be called safely even
        when some ranks might skip or diverge around a metric log site.
        """
        if not self._is_rank_zero():
            return
        self.log(name, value, sync_dist=False, **kwargs)

    def training_step(self, batch, batch_idx=None):
        step_start = time.time()
        batch = self.prepare_embeds(batch)
        clip_embeds = batch["clip_embeds"]
        image_embeds = batch["image_embeds"]
        prompt_embeds = batch["prompt_embeds"]
        video_lat = batch["video_lat"]
        K = batch["K"]

        noisy_lat, noise, t = self.add_training_noise(video_lat, K)
        flow = noise - video_lat

        tokens_per_frame = (
            self.lat_h * self.lat_w // (self.patch_size[1] * self.patch_size[2])
        )
        seq_len = video_lat.shape[2] * tokens_per_frame

        if image_embeds is not None:
            image_embeds = image_embeds[:, :, : video_lat.shape[2]]

        flow_pred = self.model(
            noisy_lat,
            t=t,
            context=prompt_embeds,
            clip_fea=clip_embeds,
            seq_len=seq_len,
            y=image_embeds,
        )

        loss = torch.nn.functional.mse_loss(flow_pred[:, :, K:], flow[:, :, K:])

        self._loss_buffer.append(loss.detach())
        step_time = time.time() - step_start
        if len(self._loss_buffer) >= self._loss_log_interval:
            avg_loss = torch.stack(self._loss_buffer).mean()
            self.log("train/loss", avg_loss, sync_dist=True)
            self.log("train/step_time_s", step_time, sync_dist=True)
            self._loss_buffer.clear()

        video_freq = self.cfg.logging.get("video_freq", 0)
        step0_vis = self.cfg.logging.get("step0_vis", False)
        should_step0_vis = self.global_step == 0 and step0_vis
        should_periodic_vis = (
            video_freq > 0
            and self.global_step > 0
            and self.global_step % video_freq == 0
        )
        if should_step0_vis or should_periodic_vis:
            torch.cuda.empty_cache()
            self.eval()
            try:
                with torch.no_grad():
                    self._training_vis(video_lat, prompt_embeds, batch)
            except Exception:
                # A vis/logging failure must never kill training: this runs on
                # rank 0 only, so an exception here desyncs the ranks and the
                # others hang in allreduce until the NCCL watchdog SIGABRTs the
                # whole job (e.g. wandb.Video -> moviepy raising on a missing
                # video-encoder dependency).
                logging.exception("[wan] _training_vis failed; skipping this vis")
            finally:
                self.train()
            gc.collect()
            torch.cuda.empty_cache()

        return loss


    def _should_run_validation_vis(self, batch_idx=None):
        """Control expensive validation visualization frequency.

        - `logging.step0_vis`: run once at step 0 when enabled.
        - `logging.val_vis_freq`: run every N global steps for later validation.
            - <= 0 means run on every validation trigger.
        - only visualize on first validation batch to avoid duplicate heavy AR runs.
        """
        if batch_idx is not None and batch_idx != 0:
            return False

        step0_vis = bool(self.cfg.logging.get("step0_vis", False))
        if self.global_step == 0:
            return step0_vis

        val_vis_freq = int(self.cfg.logging.get("val_vis_freq", 0))
        if val_vis_freq <= 0:
            return True
        return self.global_step % val_vis_freq == 0

    def validation_step(self, batch, batch_idx=None):
        self._validation_step(batch, batch_idx)

    @torch.no_grad()
    def _validation_step(self, batch, batch_idx=None):
        """Validation: loss on a training-style denoising pass, then optional AR vis.

        Always runs:
          - Training-style denoising step on validation data → logs validation/loss
        Gated by _should_run_validation_vis:
          - Training-style visualization (one K+M denoising pass, like _training_vis)
          - Autoregressive pixel-space visualization
        """
        from tqdm import tqdm

        # Slice batch to max_vis samples BEFORE prepare_embeds to avoid
        # encoding unused samples
        max_vis = 8
        for k in batch:
            if isinstance(batch[k], torch.Tensor) and batch[k].shape[0] > max_vis:
                batch[k] = batch[k][:max_vis]
            elif isinstance(batch[k], list) and len(batch[k]) > max_vis:
                batch[k] = batch[k][:max_vis]
        batch = self.prepare_embeds(batch)
        videos = batch["videos"]  # [B', T, C, H, W]
        prompt_embeds = batch["prompt_embeds"]
        clip_embeds = batch["clip_embeds"]
        image_embeds = batch["image_embeds"]
        video_lat = batch["video_lat"]

        tokens_per_frame = (
            self.lat_h * self.lat_w // (self.patch_size[1] * self.patch_size[2])
        )
        K_loss = batch["K"]
        noisy_lat, noise, t_loss = self.add_training_noise(video_lat, K_loss)
        flow_loss = noise - video_lat
        image_embeds_loss = (
            image_embeds[:, :, : video_lat.shape[2]]
            if image_embeds is not None
            else None
        )
        flow_pred_loss = self.model(
            noisy_lat,
            t=t_loss,
            context=prompt_embeds,
            clip_fea=clip_embeds,
            seq_len=video_lat.shape[2] * tokens_per_frame,
            y=image_embeds_loss,
        )
        self.log(
            "validation/loss",
            torch.nn.functional.mse_loss(
                flow_pred_loss[:, :, K_loss:], flow_loss[:, :, K_loss:]
            ),
            sync_dist=True,
        )

        # Training-style visualization (one denoising pass, no AR). Must honor the
        # val-vis gate (the docstring above always promised this): an ungated call
        # runs the wandb.Video/moviepy encode on EVERY validation pass, bypassing
        # logging.val_vis_freq.
        if self._should_run_validation_vis(batch_idx):
            self._training_vis(
                video_lat, prompt_embeds, batch, prefix_root="validation_vis"
            )

        if not self._should_run_validation_vis(batch_idx):
            return

        new_pixel_per_step = self.vae_stride[0]  # 4

        # Always provide full context (N latent frames) for best quality
        full_ctx_pixel = 1 + (self.N - 1) * self.vae_stride[0]  # e.g., 13 for N=4

        # Take context from the start of the trajectory
        start = 0
        pixel_list = videos[
            :, start : start + full_ctx_pixel
        ].clone()  # [B, full_ctx_pixel, C, H, W]

        ar_steps = self.cfg.diffusion_forcing.get("validation_ar_steps", 10)
        pbar = tqdm(
            total=ar_steps, desc="validation AR", disable=(not self._is_rank_zero())
        )

        total_time = 0
        for step_i in range(ar_steps):
            # Always use full context (N latent frames)
            ctx_pixel = full_ctx_pixel
            ar_N = self.N
            ctx_pixels = pixel_list[:, -ctx_pixel:]

            # Encode to ar_N latent frames
            ctx_lat = self.encode_video(
                rearrange(ctx_pixels, "b t c h w -> b c t h w")
            )  # [B, C, ar_N, H, W]

            # Recompute I2V conditioning from current context's first frame
            step_clip_embeds = (
                self.clip_features(ctx_pixels[:, :1])
                if hasattr(self, "clip_features")
                else None
            )

            iter_start = time.time()
            future_lat = self.sample_seq(
                ctx_lat,
                prompt_embeds,
                clip_embeds=step_clip_embeds,
                image_embeds=None,
            )  # [B, C, M, H, W]
            iter_time = time.time() - iter_start
            total_time += iter_time

            # Decode [ar_N ctx + 1st generated] latent → pixel frames
            decode_lat = torch.cat([ctx_lat, future_lat[:, :, :1]], dim=2)
            decoded_pixels = self.decode_latents(decode_lat, decode_outputs=["rgb"])[
                "rgb"
            ]

            # Take last stride (4) pixel frames as newly generated
            new_frames = decoded_pixels[:, -new_pixel_per_step:]  # [B, 4, C, H, W]
            pixel_list = torch.cat([pixel_list, new_frames], dim=1)
            del decode_lat, decoded_pixels, future_lat, ctx_lat, new_frames
            torch.cuda.empty_cache()

            pbar.update(1)

        pbar.close()

        # pixel_list: [B, 1 + ar_steps * stride, C, H, W]
        total_gen_pixel = pixel_list.shape[1]

        # GT: corresponding pixel frames from original video
        gt_end = min(start + total_gen_pixel, videos.shape[1])
        video_gt = videos[:, start:gt_end]

        # Log timing
        self.log("validation/total_time_s", total_time, sync_dist=False)
        self.log("validation/iterations", float(ar_steps), sync_dist=False)
        self.log("validation/time_per_iter_s", total_time / ar_steps, sync_dist=False)

        base_ar_caption = f"ar: ctx={full_ctx_pixel}px/{self.N}lat, {ar_steps}steps, total={total_gen_pixel}px"
        prompts = batch.get("prompts", None)
        ar_per_sample = None
        if prompts:
            ar_per_sample = [f"{base_ar_caption} | {p}" for p in prompts]
        caption = ar_per_sample[0] if ar_per_sample else base_ar_caption

        want_flow_rgb = (
            "flow_rgb" in self.decode_outputs_cfg and self.flow_decoder_vae is not None
        )
        if want_flow_rgb:
            pred_lat = self.encode_video(
                rearrange(pixel_list, "b t c h w -> b c t h w")
            )
            flow = self.decode_latents(pred_lat, decode_outputs=["flow"]).get(
                "flow", None
            )
            if flow is not None:
                total_t = pixel_list.shape[1]
                pred_flow = rearrange(flow, "b t c h w -> b c t h w")
                flow_panel = build_pred_flow_panel(
                    pred_flow, total_t, full_ctx_pixel, self.height, self.width
                )
                of = batch.get("optical_flow")
                gt_flow_panel = (
                    build_gt_flow_panel(
                        of, total_t, self.height, self.width, start=start
                    )
                    if of is not None
                    else None
                )
                panels = [(pixel_list, True), (flow_panel, False), (video_gt, True)]
                if gt_flow_panel is not None:
                    panels.append((gt_flow_panel, False))
                flow_suffix = " | pred | flow_rgb | gt | gt_flow"
                ar_flow_captions = (
                    [c + flow_suffix for c in ar_per_sample] if ar_per_sample else None
                )
                self._log_panels(
                    panels,
                    prefix=f"validation_vis/ar_{ar_steps}steps",
                    caption=caption + flow_suffix,
                    ctx_pixel_frames=full_ctx_pixel,
                    per_sample_captions=ar_flow_captions,
                )
                return

        # regular rgb logging
        self._log_panels(
            [(pixel_list, True), (video_gt, True)],
            prefix=f"validation_vis/ar_{ar_steps}steps",
            caption=caption,
            ctx_pixel_frames=full_ctx_pixel,
            per_sample_captions=ar_per_sample,
        )

    @torch.no_grad()
    def _training_vis(self, video_lat, prompt_embeds, batch, prefix_root="train_vis"):
        """v2 training visualization: pixel-space context + generate M frames.

        1. Sample context pixel frames from batch (random position)
        2. Encode to N latent frames (always full context)
        3. Generate M (=4) future latent frames
        4. Decode full [vis_N+M] latent → pixel frames (pred)
        5. GT = corresponding pixel frames from same position
        """
        M = self.M
        max_vis = 8  # limit samples for faster vis
        clip_embeds = batch.get("clip_embeds", None)
        image_embeds = batch.get("image_embeds", None)
        videos = batch["videos"][:max_vis]  # [B', T, C, H, W]
        prompt_embeds = prompt_embeds[:max_vis]
        if clip_embeds is not None:
            clip_embeds = clip_embeds[:max_vis]
        if image_embeds is not None:
            image_embeds = image_embeds[:max_vis]
        T_pixel = videos.shape[1]

        # Always use full context (N latent frames) for clearest visualization.
        vis_N = self.N
        ctx_pixel = 1 + (vis_N - 1) * self.vae_stride[0]
        total_pixel = 1 + (vis_N + M - 1) * self.vae_stride[0]

        # Random start position (uniform over whole sequence)
        max_start = T_pixel - total_pixel
        if dist.is_initialized() and dist.get_world_size() > 1:
            if self._is_rank_zero():
                start_value = np.random.randint(0, max(max_start, 0) + 1)
            else:
                start_value = 0
            start_tensor = torch.tensor(
                [start_value], device=video_lat.device, dtype=torch.long
            )
            dist.broadcast(start_tensor, src=0)
            start = int(start_tensor.item())
        else:
            start = np.random.randint(0, max(max_start, 0) + 1)

        # Context: consecutive pixel frames determined by vis_N
        ctx_pixels = videos[:, start : start + ctx_pixel]  # [B, 5, C, H, W]
        ctx_lat = self.encode_video(
            rearrange(ctx_pixels, "b t c h w -> b c t h w")
        )  # [B, C, N, H, W]

        vis_start = time.time()
        pred_future_lat = self.sample_seq(
            ctx_lat,
            prompt_embeds,
            clip_embeds=clip_embeds,
            image_embeds=image_embeds,
        )  # [B, C, M, H, W]
        vis_time = time.time() - vis_start
        self._log_rank_zero("train/vis_time_s", vis_time)

        # Decode full predicted sequence [N+M] latent → total_pixel pixel frames
        pred_full_lat = torch.cat([ctx_lat, pred_future_lat], dim=2)
        want_flow_rgb = (
            "flow_rgb" in self.decode_outputs_cfg and self.flow_decoder_vae is not None
        )
        decode_outputs = ["rgb", "flow"] if want_flow_rgb else ["rgb"]
        decoded = self.decode_latents(pred_full_lat, decode_outputs=decode_outputs)
        video_pred = decoded["rgb"]

        # GT: corresponding pixel frames from original video
        gt_end = min(start + total_pixel, T_pixel)
        video_gt = videos[:, start:gt_end]  # [B, <=total_pixel, C, H, W]

        prompts = batch.get("prompts", None)
        base_caption = (
            f"ctx={ctx_pixel}px/{vis_N}lat, pred={M}lat/{total_pixel - ctx_pixel}px"
        )
        per_sample_captions = None
        if prompts:
            n = min(len(prompts), max_vis)
            per_sample_captions = [f"{base_caption} | {prompts[i]}" for i in range(n)]
        caption = per_sample_captions[0] if per_sample_captions else base_caption

        if want_flow_rgb and "flow" in decoded:
            pred_flow = rearrange(decoded["flow"], "b t c h w -> b c t h w")
            total_T = video_pred.shape[1]
            flow_panel = build_pred_flow_panel(
                pred_flow, total_T, ctx_pixel, self.height, self.width
            )
            of = batch.get("optical_flow")
            gt_flow_panel = (
                build_gt_flow_panel(
                    of[:max_vis], total_T, self.height, self.width, start=start
                )
                if of is not None
                else None
            )
            panels = [(video_pred, True), (flow_panel, False), (video_gt, True)]
            if gt_flow_panel is not None:
                panels.append((gt_flow_panel, False))
            flow_suffix = " | pred | flow_rgb | gt | gt_flow"
            flow_captions = (
                [c + flow_suffix for c in per_sample_captions]
                if per_sample_captions
                else None
            )
            self._log_panels(
                panels,
                prefix=f"{prefix_root}/ctx{vis_N}_pred{M}",
                caption=caption + flow_suffix,
                ctx_pixel_frames=ctx_pixel,
                per_sample_captions=flow_captions,
            )
        else:
            self._log_panels(
                [(video_pred, True), (video_gt, True)],
                prefix=f"{prefix_root}/ctx{vis_N}_pred{M}",
                caption=caption,
                ctx_pixel_frames=ctx_pixel,
                per_sample_captions=per_sample_captions,
            )

    def _log_video_batch(self, videos_dict, fps=10, caption=None, captions=None):
        """Log multiple videos to wandb in a single call.

        Uses commit=False so video data is attached to the current wandb step
        without advancing the step counter; Lightning commits on its next flush.

        Args:
            videos_dict: {key: tensor} where tensor is [T, C, H, W] or [B, T, C, H, W]
            fps: frame rate
            caption: single caption for all videos (ignored if captions is set)
            captions: {key: caption} per-video captions
        """
        # A None fps (e.g. an algo config without logging.fps) reaches moviepy as
        # ffmpeg '-r %.02f' % None -> TypeError that kills the rank.
        fps = fps if fps else 4
        import wandb as wb

        if (
            self.logger is None
            or not hasattr(self.logger, "experiment")
            or not hasattr(self.logger.experiment, "log")
        ):
            return

        log_dict = {}
        for key, video in videos_dict.items():
            if isinstance(video, torch.Tensor):
                video = video.detach().cpu().float().numpy()
            if video.dtype != np.uint8:
                video = np.clip(video, a_min=0, a_max=1) * 255
                video = video.astype(np.uint8)
            cap = captions.get(key, caption) if captions else caption
            log_dict[key] = wb.Video(video, fps=fps, format="mp4", caption=cap)

        self.logger.experiment.log(log_dict, commit=False)
        logging.info(
            f"Logged {len(log_dict)} videos to wandb at step {self.global_step}"
        )

    def _gather_videos(self, video):
        """Gather videos across GPUs. Returns [P*B, T, C, H, W]."""
        if dist.is_initialized() and dist.get_world_size() > 1:
            return rearrange(self.all_gather(video), "p b ... -> (p b) ...")
        return video  # single GPU: already [B, T, C, H, W]

    def _log_panels(
        self, panels, prefix, caption, ctx_pixel_frames=0, per_sample_captions=None
    ):
        """Concatenate video panels side by side and log to wandb.

        Args:
            panels: list of (tensor [B, T, C, H, W], needs_scale: bool).
                    Tensors in [-1, 1] when needs_scale=True, [0, 1] otherwise.
            prefix: wandb key prefix.
            caption: video caption (fallback when per_sample_captions is None).
            ctx_pixel_frames: leading frames of the first panel to mark with a red border.
            per_sample_captions: optional list of str, one caption per sample in the batch.
        """
        processed = [v.cpu() * 0.5 + 0.5 if s else v.cpu() for v, s in panels]
        max_t = max(v.shape[1] for v in processed)
        processed = [pad_temporal(v, max_t) for v in processed]

        if ctx_pixel_frames > 0:
            processed[0] = processed[0].clone()
            for bi in range(processed[0].shape[0]):
                add_red_border(processed[0][bi, :ctx_pixel_frames])

        video_vis = torch.cat(processed, dim=-1)
        video_vis = self._gather_videos(video_vis)

        if (
            per_sample_captions is not None
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            gathered = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, per_sample_captions)
            per_sample_captions = [c for sublist in gathered for c in sublist]

        if self._is_rank_zero():
            n_vis = min(len(video_vis), 8)
            captions_dict = None
            if per_sample_captions is not None:
                captions_dict = {
                    f"{prefix}/traj_{i}": per_sample_captions[i]
                    for i in range(min(n_vis, len(per_sample_captions)))
                }
            self._log_video_batch(
                {f"{prefix}/traj_{i}": video_vis[i] for i in range(n_vis)},
                fps=self.cfg.logging.fps,
                caption=caption,
                captions=captions_dict,
            )

        # Barrier so rank 0's wandb upload doesn't stall other ranks waiting
        # for the next collective (e.g. sync_dist allreduce for validation/loss).
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.barrier()
