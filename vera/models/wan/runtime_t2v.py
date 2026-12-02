"""WAN text-to-video methods shared by inference and training, without Lightning."""
from __future__ import annotations

import logging

import torch
from einops import rearrange, repeat

from vera.models.loading import load_wan_tuned_state_dict
from vera.models.wan.modules.model import WanModel, WanAttentionBlock, rope_params
from vera.models.wan.modules.t5 import umt5_xxl, T5CrossAttention, T5SelfAttention, T5Encoder
from vera.models.wan.modules.tokenizers import HuggingfaceTokenizer
from vera.models.wan.modules.vae import video_vae_factory
from vera.models.wan.utils.fm_solvers import (
    FlowDPMSolverMultistepScheduler,
    get_sampling_sigmas,
    retrieve_timesteps,
)
from vera.models.wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from vera.models.wan.utils.optical_flow import flow_to_rgb
from vera.utils.ckpt_utils import extract_flow_decoder_vae_state_dict


class _InferenceModule(torch.nn.Module):
    """nn.Module with the dtype/device attributes consumed by shared WAN code."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.debug = cfg.get("debug", False)
        self._trainer = None
        self._runtime_device = torch.device("cpu")
        self._runtime_dtype = torch.get_default_dtype()

    @property
    def device(self):
        return self._runtime_device

    @property
    def dtype(self):
        return self._runtime_dtype

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        probe = fn(torch.empty(0, device=self._runtime_device, dtype=self._runtime_dtype))
        self._runtime_device = probe.device
        self._runtime_dtype = probe.dtype
        return result


class WanTextToVideoRuntimeMixin:
    def __init__(self, cfg):
        self.num_train_timesteps = cfg.num_train_timesteps
        self.height = cfg.height
        self.width = cfg.width
        self.n_frames = cfg.n_frames
        self.gradient_checkpointing_rate = cfg.gradient_checkpointing_rate
        self.sample_solver = cfg.sample_solver
        self.sample_steps = cfg.sample_steps
        self.sample_shift = cfg.sample_shift
        self.lang_guidance = cfg.lang_guidance
        self.neg_prompt = cfg.neg_prompt
        self.hist_guidance = cfg.hist_guidance
        self.sliding_hist = cfg.sliding_hist
        self.diffusion_forcing = cfg.diffusion_forcing
        self.vae_stride = cfg.vae.stride
        self.patch_size = cfg.model.patch_size
        self.diffusion_type = cfg.diffusion_type  # "discrete"  # or "continuous"
        self.M = cfg.diffusion_forcing.get("M", None)
        self.N = cfg.diffusion_forcing.get("N", None)
        self.skip_text_encoder = cfg.get("skip_text_encoder", False)
        self.vae_num_views = int(cfg.get("vae_num_views", 1))
        self.flow_decoder_cfg = cfg.get("flow_decoder", None)
        self.flow_train_multiplier = (
            self.flow_decoder_cfg.get("flow_train_multiplier", 1.0)
            if self.flow_decoder_cfg is not None
            else 1.0
        )
        inference_cfg = cfg.get("inference", {})
        decode_outputs = inference_cfg.get("decode_outputs", ["rgb"])
        if decode_outputs is None:
            decode_outputs = ["rgb"]
        elif isinstance(decode_outputs, str):
            decode_outputs = [decode_outputs]
        else:
            decode_outputs = list(decode_outputs)
        self.decode_outputs_cfg = decode_outputs
        validation_n_frames = cfg.diffusion_forcing.get("validation_n_frames", None)
        self.validation_lat_t = (
            1 + (validation_n_frames - 1) // cfg.vae.stride[0]
            if validation_n_frames is not None
            else None
        )

        self.lat_h = self.height // self.vae_stride[1]
        self.lat_w = self.width // self.vae_stride[2]
        self.lat_t = 1 + (self.n_frames - 1) // self.vae_stride[0]
        self.lat_c = cfg.vae.z_dim
        self.max_area = self.height * self.width
        self.max_tokens = (
            self.lat_t
            * self.lat_h
            * self.lat_w
            // (self.patch_size[1] * self.patch_size[2])
        )

        self.load_prompt_embed = cfg.load_prompt_embed
        self.load_video_latent = cfg.load_video_latent
        if (self.sliding_hist - 1) % self.vae_stride[0] != 0:
            raise ValueError(
                "sliding_hist - 1 must be a multiple of vae_stride[0] due to temporal "
                f"vae. Got {self.sliding_hist} and vae stride {self.vae_stride[0]}"
            )
        super().__init__(cfg)

    @staticmethod
    def classes_to_shard():
        # WanVAE_ excluded: Conv layers can corrupt under per-module FSDP wrapping.
        classes = {WanAttentionBlock, T5CrossAttention, T5SelfAttention, T5Encoder}
        return classes

    @property
    def device(self):
        """Device for inference; when set by the pipeline, use that instead of Lightning's."""
        return self.__dict__.get("device", super().device)

    @device.setter
    def device(self, value):
        self.__dict__["device"] = value

    @property
    def is_inference(self) -> bool:
        return self._trainer is None or not self.trainer.training

    @property
    def flow_decoder_vae(self):
        """Flow decoder stored outside nn.Module tree to avoid FSDP sharding."""
        if hasattr(self, "_flow_decoder_container") and self._flow_decoder_container:
            return self._flow_decoder_container[0]
        return None

    def configure_model(self):
        logging.info("Building model...")
        # Initialize text encoder
        if self.skip_text_encoder:
            self.text_encoder = None
            self.tokenizer = None
        elif not self.cfg.load_prompt_embed or self.lang_guidance:
            # T5 checkpoint is bf16; create on CPU so load_state_dict converts bf16→fp32
            text_encoder = (
                umt5_xxl(
                    encoder_only=True,
                    return_tokenizer=False,
                    dtype=torch.bfloat16 if self.is_inference else self.dtype,
                    device=torch.device("cpu"),
                )
                .eval()
                .requires_grad_(False)
            )
            if self.cfg.text_encoder.ckpt_path is not None:
                text_encoder.load_state_dict(
                    torch.load(
                        self.cfg.text_encoder.ckpt_path,
                        map_location="cpu",
                        weights_only=True,
                        mmap=True,
                    )
                )
            if self.cfg.text_encoder.compile:
                text_encoder = torch.compile(text_encoder)
            self.text_encoder = text_encoder

            # Initialize tokenizer
            self.tokenizer = HuggingfaceTokenizer(
                name=self.cfg.text_encoder.name,
                seq_len=self.cfg.text_encoder.text_len,
                clean="whitespace",
            )
        else:
            self.text_encoder = None
            self.tokenizer = HuggingfaceTokenizer(
                name=self.cfg.text_encoder.name,
                seq_len=self.cfg.text_encoder.text_len,
                clean="whitespace",
            )

        # Initialize VAE
        self.vae = (
            video_vae_factory(
                pretrained_path=self.cfg.vae.ckpt_path,
                z_dim=self.cfg.vae.z_dim,
            )
            .eval()
            .requires_grad_(False)
        ).to(self.dtype)
        self.register_buffer(
            "vae_mean", torch.tensor(self.cfg.vae.mean, dtype=self.dtype)
        )
        self.register_buffer(
            "vae_inv_std", 1.0 / torch.tensor(self.cfg.vae.std, dtype=self.dtype)
        )
        self.vae_scale = [self.vae_mean, self.vae_inv_std]
        if self.cfg.vae.compile:
            self.vae = torch.compile(self.vae)

        # Initialize main diffusion model
        if self.cfg.model.ckpt_path is None and self.cfg.model.tuned_ckpt_path is None:
            # No pretrained weights — create model from config (e.g. wan_toy)
            self.model = WanModel(
                model_type=self.cfg.model.model_type,
                patch_size=self.cfg.model.patch_size,
                text_len=self.cfg.text_encoder.text_len,
                in_dim=self.cfg.model.in_dim,
                dim=self.cfg.model.dim,
                ffn_dim=self.cfg.model.ffn_dim,
                freq_dim=self.cfg.model.freq_dim,
                text_dim=self.cfg.text_encoder.text_dim,
                out_dim=self.cfg.model.out_dim,
                num_heads=self.cfg.model.num_heads,
                num_layers=self.cfg.model.num_layers,
                window_size=self.cfg.model.window_size,
                qk_norm=self.cfg.model.qk_norm,
                cross_attn_norm=self.cfg.model.cross_attn_norm,
                eps=self.cfg.model.eps,
            )
        elif self.cfg.model.tuned_ckpt_path is None:
            self.model = WanModel.from_pretrained(self.cfg.model.ckpt_path)
        else:
            with torch.device("meta"):
                self.model = WanModel.from_config(
                    WanModel._dict_from_json_file(
                        self.cfg.model.ckpt_path + "/config.json"
                    )
                )
            if self.is_inference:
                self.model.to(torch.bfloat16)
            self.model.load_state_dict(self._load_tuned_state_dict(), assign=True)
            # Regenerate non-parameter tensors that were created on meta device
            self._rebuild_rope_freqs()
        if not self.is_inference:
            self.model.to(self.dtype).train()
        if self.gradient_checkpointing_rate > 0:
            self.model.gradient_checkpointing_enable(p=self.gradient_checkpointing_rate)
        if self.cfg.model.compile:
            self.model = torch.compile(self.model)

        # Log total (unsharded) model size for clarity (FSDP summary shows per-GPU)
        model_params = sum(p.numel() for p in self.model.parameters())
        ckpt_src = (
            self.cfg.model.tuned_ckpt_path or self.cfg.model.ckpt_path or "scratch"
        )
        logging.info(
            f"WanModel loaded from {ckpt_src}: "
            f"{model_params/1e9:.2f}B params (dim={self.cfg.model.dim}, "
            f"layers={self.cfg.model.num_layers}, type={self.cfg.model.model_type})"
        )

        # Initialize flow decoder (optical flow prediction from VAE latents)
        # Stored outside nn.Module tree so FSDP does not shard it.
        # This decoder is inference-only in this module; it is trained separately.
        self._flow_decoder_container = []
        if self.flow_decoder_cfg is not None and self.flow_decoder_cfg.get(
            "enabled", False
        ):
            flow_ckpt_path = self.flow_decoder_cfg.get(
                "ckpt_path", self.cfg.vae.ckpt_path
            )
            _fd = video_vae_factory(
                pretrained_path=self.cfg.vae.ckpt_path,
                z_dim=self.cfg.vae.z_dim,
                out_channels=2,
            ).to(self.dtype)
            _fd.requires_grad_(False).eval()
            # A separate flow-decoder checkpoint is loaded on top, keeping only the keys
            # whose names and shapes match the VAE.
            if flow_ckpt_path != self.cfg.vae.ckpt_path:
                flow_state = extract_flow_decoder_vae_state_dict(flow_ckpt_path)
                model_state = _fd.state_dict()
                filtered = {
                    k: v
                    for k, v in flow_state.items()
                    if k in model_state
                    and hasattr(v, "shape")
                    and v.shape == model_state[k].shape
                }
                _fd.load_state_dict(filtered, assign=True, strict=False)
                logging.info(
                    f"Flow decoder overlay load from {flow_ckpt_path}: "
                    f"{len(filtered)}/{len(model_state)} params loaded"
                )
            self._flow_decoder_container = [_fd]
            self.register_buffer(
                "flow_vae_mean", torch.tensor(self.cfg.vae.mean, dtype=self.dtype)
            )
            self.register_buffer(
                "flow_vae_inv_std",
                1.0 / torch.tensor(self.cfg.vae.std, dtype=self.dtype),
            )
            # NOTE: same as vae_scale — do not cache in a list (stale CPU refs after .to())
            flow_params = sum(p.numel() for p in _fd.parameters())
            logging.info(
                f"Flow decoder initialized for decode-only usage: {flow_params/1e6:.1f}M params"
            )

        self.training_scheduler, self.training_timesteps = self.build_scheduler(True)

    def _rebuild_rope_freqs(self):
        """Recompute the rotary frequency table of a model built on the meta device."""
        d = self.cfg.model.dim // self.cfg.model.num_heads
        self.model.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
            ],
            dim=1,
        )

    def _load_tuned_state_dict(self, prefix="model."):
        return load_wan_tuned_state_dict(self.cfg.model.tuned_ckpt_path, prefix=prefix)

    def _is_rank_zero(self):
        try:
            return self.global_rank == 0
        except Exception:
            return True

    def build_scheduler(self, is_training=True):
        # Solver
        if self.sample_solver == "unipc":
            scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps,
                shift=self.sample_shift,
                use_dynamic_shifting=False,
            )
            if not is_training:
                scheduler.set_timesteps(
                    self.sample_steps, device=self.device, shift=self.sample_shift
                )
            timesteps = scheduler.timesteps
        elif self.sample_solver == "dpm++":
            scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps,
                shift=self.sample_shift,
                use_dynamic_shifting=False,
            )
            if not is_training:
                sampling_sigmas = get_sampling_sigmas(
                    self.sample_steps, self.sample_shift
                )
                timesteps, _ = retrieve_timesteps(
                    scheduler, device=self.device, sigmas=sampling_sigmas
                )
        else:
            raise NotImplementedError("Unsupported solver.")
        return scheduler, timesteps

    def encode_text(self, texts):
        ids, mask = self.tokenizer(texts, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.text_encoder(ids, mask)
        return [u[:v] for u, v in zip(context, seq_lens)]

    def encode_video(self, videos):
        """videos: [B, C, T, H, W].

        If vae_num_views > 1, split horizontal view tiles before VAE encode
        and concatenate latent tiles back along width. This matches the original
        training path for multi-view DROID checkpoints while preserving the
        old single-view behavior when vae_num_views is absent.
        """
        if self.vae_num_views > 1:
            V = self.vae_num_views
            W = videos.shape[-1]
            assert W % V == 0, f"W={W} not divisible by vae_num_views={V}"
            W_pv = W // V
            latents = []
            for view_idx in range(V):
                chunk = videos[..., view_idx * W_pv : (view_idx + 1) * W_pv]
                latents.append(
                    self.vae.encode(
                        chunk.to(dtype=self.vae_mean.dtype),
                        [self.vae_mean, self.vae_inv_std],
                    )
                )
            return torch.cat(latents, dim=-1)
        return self.vae.encode(
            videos.to(dtype=self.vae_mean.dtype), [self.vae_mean, self.vae_inv_std]
        )

    def decode_video(self, zs):
        if self.vae_num_views > 1:
            V = self.vae_num_views
            W_lat = zs.shape[-1]
            assert W_lat % V == 0, f"W_lat={W_lat} not divisible by vae_num_views={V}"
            W_lat_pv = W_lat // V
            pixels = []
            for view_idx in range(V):
                chunk = zs[..., view_idx * W_lat_pv : (view_idx + 1) * W_lat_pv]
                pixels.append(
                    self.vae.decode(
                        chunk.to(dtype=self.vae_mean.dtype),
                        [self.vae_mean, self.vae_inv_std],
                    )
                )
            return torch.cat(pixels, dim=-1).clamp_(-1, 1)
        return self.vae.decode(
            zs.to(dtype=self.vae_mean.dtype), [self.vae_mean, self.vae_inv_std]
        ).clamp_(-1, 1)

    def flow_decode(self, latents):
        """Decode latents through flow decoder → optical flow [B, 2, T_out, H, W].

        VAE decode gives (T_lat-1)*4+1 frames; slice first frame → (T_lat-1)*4.
        """
        if self.flow_decoder_vae is None:
            raise RuntimeError(
                "Flow decoder requested but not initialized. "
                "Enable `algorithm.flow_decoder.enabled=true` and set a valid flow decoder checkpoint."
            )
        flow_out = self.flow_decoder_vae.decode(
            latents, [self.flow_vae_mean, self.flow_vae_inv_std]
        )
        return flow_out[:, :, 1:] / self.flow_train_multiplier

    @torch.no_grad()
    def decode_latents(self, video_lat, decode_outputs=None):
        if decode_outputs is None:
            outputs = self.decode_outputs_cfg
        elif isinstance(decode_outputs, str):
            outputs = [decode_outputs]
        else:
            outputs = list(decode_outputs)
        outputs = set(outputs)

        decoded = {}
        if "rgb" in outputs:
            video_pred = self.decode_video(video_lat)
            decoded["rgb"] = rearrange(video_pred, "b c t h w -> b t c h w")

        if "flow" in outputs or "flow_rgb" in outputs:
            self._ensure_flow_decoder_device()
            flow = self.flow_decode(video_lat)
            if "flow" in outputs:
                decoded["flow"] = rearrange(flow, "b c t h w -> b t c h w")
            if "flow_rgb" in outputs:
                decoded["flow_rgb"] = rearrange(
                    flow_to_rgb(flow), "b c t h w -> b t c h w"
                )

        return decoded

    def remove_noise(self, flow_pred, t, video_pred_lat):
        b, _, f = video_pred_lat.shape[:3]
        video_pred_lat = rearrange(video_pred_lat, "b c f h w -> (b f) c h w")
        flow_pred = rearrange(flow_pred, "b c f h w -> (b f) c h w")
        if t.ndim == 1:
            t = repeat(t, "b -> (b f)", f=f)
        elif t.ndim == 2:
            t = t.flatten()
        video_pred_lat = self.inference_scheduler.step(
            flow_pred,
            t,
            video_pred_lat,
            return_dict=False,
        )[0]
        video_pred_lat = rearrange(video_pred_lat, "(b f) c h w -> b c f h w", b=b)
        return video_pred_lat

    def _ensure_flow_decoder_device(self):
        """Move flow decoder to the correct GPU and dtype (lazy, since it's outside nn.Module tree)."""
        fd = self.flow_decoder_vae
        if fd is not None:
            p = next(fd.parameters())
            if p.device != self.device or p.dtype != self.dtype:
                fd.to(self.device, self.dtype)

    @torch.no_grad()
    def sample_seq(
        self, context_lat, prompt_embeds, clip_embeds=None, image_embeds=None
    ):
        """Generate M future latent frames given context latent frames.

        Args:
            context_lat: [B, C, K, H, W] - clean context latent frames (K <= N)
            prompt_embeds: list of [seq_len, dim] per sample
        Returns:
            future_lat: [B, C, M, H, W] - denoised future latent frames
        """
        b, c, K, h, w = context_lat.shape
        M = self.M

        self.inference_scheduler, self.inference_timesteps = self.build_scheduler(False)

        tokens_per_frame = (
            self.lat_h * self.lat_w // (self.patch_size[1] * self.patch_size[2])
        )
        seq_len = (K + M) * tokens_per_frame

        # For I2V: create zero image_embeds with correct temporal dim if needed
        if self.cfg.model.model_type == "i2v":
            if image_embeds is None:
                image_embeds = torch.zeros(
                    b,
                    4 + self.lat_c,
                    K + M,
                    h,
                    w,
                    device=context_lat.device,
                    dtype=context_lat.dtype,
                )
            elif image_embeds.shape[2] != K + M:
                image_embeds = image_embeds[:, :, : K + M]
            if clip_embeds is None:
                clip_embeds = self.clip_features(
                    torch.zeros(
                        b,
                        1,
                        3,
                        self.height,
                        self.width,
                        device=context_lat.device,
                        dtype=context_lat.dtype,
                    )
                )

        # Start future from random noise
        future_lat = torch.randn(
            b, c, M, h, w, device=context_lat.device, dtype=context_lat.dtype
        )

        lang_guidance = self.lang_guidance if self.lang_guidance else 0
        hist_guidance = self.hist_guidance if self.hist_guidance else 0
        if lang_guidance:
            neg_prompt_embeds = self.encode_text([self.neg_prompt] * b)

        from tqdm import tqdm as _tqdm

        pbar = _tqdm(
            self.inference_timesteps,
            desc=f"WAN denoise (K={K} M={M} tok={seq_len})",
            leave=False,
            disable=(not self._is_rank_zero()),
        )
        for t in pbar:
            # Concat context (clean) + future (noisy)
            video_pred_lat = torch.cat([context_lat, future_lat], dim=2)

            # Timesteps: context = near-zero (clean), future = current t
            t_expanded = torch.full((b, K + M), t, device=self.device)
            t_expanded[:, :K] = self.inference_timesteps[-1]

            flow_pred = self.model(
                video_pred_lat,
                t=t_expanded,
                context=prompt_embeds,
                seq_len=seq_len,
                clip_fea=clip_embeds,
                y=image_embeds,
            )

            if lang_guidance:
                no_lang_flow_pred = self.model(
                    video_pred_lat,
                    t=t_expanded,
                    context=neg_prompt_embeds,
                    seq_len=seq_len,
                    clip_fea=clip_embeds,
                    y=image_embeds,
                )
            else:
                no_lang_flow_pred = torch.zeros_like(flow_pred)

            if hist_guidance:
                no_hist_video_pred_lat = torch.cat(
                    [torch.randn_like(context_lat), future_lat], dim=2
                )
                t_hist = t_expanded.clone()
                t_hist[:, :K] = self.inference_timesteps[0]
                no_hist_flow_pred = self.model(
                    no_hist_video_pred_lat,
                    t=t_hist,
                    context=prompt_embeds,
                    seq_len=seq_len,
                    clip_fea=clip_embeds,
                    y=image_embeds,
                )
            else:
                no_hist_flow_pred = torch.zeros_like(flow_pred)

            flow_pred = (
                flow_pred * (1 + lang_guidance + hist_guidance)
                - lang_guidance * no_lang_flow_pred
                - hist_guidance * no_hist_flow_pred
            )

            # Remove noise using scalar t (scheduler expects scalar timestep).
            # Context frames get incorrect denoising but are overwritten next iteration.
            updated_lat = self.remove_noise(flow_pred, t, video_pred_lat)
            future_lat = updated_lat[:, :, K:]

        return future_lat

    @torch.no_grad()
    def sample_seq_v2(
        self, context_lat, prompt_embeds, clip_embeds=None, image_embeds=None
    ):
        """Generate M future latent frames from clean context latents.

        The planning pipeline uses this path when `skip_text_encoder=True`. Unlike `sample_seq()`, it does not
        apply language/history guidance branches that require tokenizer-backed text
        encoding at inference time.
        """
        b, c, K, h, w = context_lat.shape
        M = self.M

        self.inference_scheduler, self.inference_timesteps = self.build_scheduler(False)

        tokens_per_frame = (
            self.lat_h * self.lat_w // (self.patch_size[1] * self.patch_size[2])
        )
        seq_len = (K + M) * tokens_per_frame

        if self.cfg.model.model_type == "i2v":
            if image_embeds is None:
                image_embeds = torch.zeros(
                    b,
                    4 + self.lat_c,
                    K + M,
                    h,
                    w,
                    device=context_lat.device,
                    dtype=context_lat.dtype,
                )
            elif image_embeds.shape[2] != K + M:
                image_embeds = image_embeds[:, :, : K + M]
            if clip_embeds is None:
                clip_embeds = self.clip_features(
                    torch.zeros(
                        b,
                        1,
                        3,
                        self.height,
                        self.width,
                        device=context_lat.device,
                        dtype=context_lat.dtype,
                    )
                )

        future_lat = torch.randn(
            b, c, M, h, w, device=context_lat.device, dtype=context_lat.dtype
        )

        from tqdm import tqdm as _tqdm

        pbar = _tqdm(
            self.inference_timesteps,
            desc=f"WAN denoise (K={K} M={M} tok={seq_len})",
            leave=False,
            disable=(not self._is_rank_zero()),
        )
        for t in pbar:
            video_pred_lat = torch.cat([context_lat, future_lat], dim=2)

            t_expanded = torch.full((b, K + M), t, device=self.device)
            t_expanded[:, :K] = self.inference_timesteps[-1]

            flow_pred = self.model(
                video_pred_lat,
                t=t_expanded,
                context=prompt_embeds,
                seq_len=seq_len,
                clip_fea=clip_embeds,
                y=image_embeds,
            )

            updated_lat = self.remove_noise(flow_pred, t, video_pred_lat)
            future_lat = updated_lat[:, :, K:]

        return future_lat


class WanTextToVideoRuntime(WanTextToVideoRuntimeMixin, _InferenceModule):
    """WAN inference model preserving the training module state-dict layout."""
