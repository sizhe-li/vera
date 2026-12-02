import torch
import torch.nn as nn
from einops import rearrange
from transformers import get_scheduler
from vera.models.wan.runtime_i2v import WanImageToVideoRuntimeMixin
from vera.training.tasks.wan.wan_t2v import WanTextToVideo


class WanImageToVideo(WanImageToVideoRuntimeMixin, WanTextToVideo):
    """
    Main class for WanImageToVideo, inheriting from WanTextToVideo
    """

    def __init__(self, cfg):
        model_cfg = cfg.model
        if model_cfg.get("require_tuned_ckpt", False) and not model_cfg.get("tuned_ckpt_path"):
            raise ValueError(
                "algorithm.model.tuned_ckpt_path is not set. Set VERA_WAN_TUNED_CKPT to the"
                " checkpoint file to fine-tune from, or pass algorithm.model.tuned_ckpt_path=<file>."
                " To start from the Wan2.1 I2V base weights instead, pass"
                " algorithm.model.require_tuned_ckpt=false."
            )
        super().__init__(cfg)

    @torch.no_grad()
    def prepare_embeds(self, batch):
        batch = super().prepare_embeds(batch)

        videos = batch["videos"]
        images = videos[:, :1]

        batch_size, t, _, h, w = videos.shape
        lat_c, lat_t, lat_h, lat_w = self.lat_c, self.lat_t, self.lat_h, self.lat_w

        clip_embeds = self.clip_features(images)
        batch["clip_embeds"] = clip_embeds

        mask = torch.zeros(
            batch_size,
            self.vae_stride[0],
            lat_t,
            lat_h,
            lat_w,
            device=self.device,
            dtype=self.dtype,
        )
        # Bounding box conditioning (optional — zeros when dataset lacks bbox)
        if "has_bbox" in batch:
            has_bbox = batch["has_bbox"]  # [B, 2]
            bbox_render = batch["bbox_render"]  # [B, 2, H, W]
            mask[:, 2, 0] = has_bbox[..., 0, None, None]
            mask[:, 2, -1] = has_bbox[..., -1, None, None]
            bbox_render_resized = nn.functional.interpolate(
                bbox_render,
                size=(lat_h, lat_w),
                mode="bicubic",
                align_corners=False,
            )
            mask[:, 3, 0] = bbox_render_resized[:, 0]
            mask[:, 3, -1] = bbox_render_resized[:, -1]

        if self.diffusion_forcing.enabled:
            image_embeds = torch.zeros(
                batch_size,
                4 + lat_c,
                lat_t,
                lat_h,
                lat_w,
                device=self.device,
                dtype=self.dtype,
            )
        else:
            padded_images = torch.zeros(batch_size, 3, t - 1, h, w, device=self.device)
            padded_images = torch.cat(
                [rearrange(images, "b 1 c h w -> b c 1 h w"), padded_images], dim=2
            )
            image_embeds = self.encode_video(
                padded_images
            )  # b, lat_c, lat_t, lat_h, lat_w
            image_embeds = torch.cat([mask, image_embeds], 1)
            mask[:, :2, 0] = 1
        batch["image_embeds"] = image_embeds

        return batch

    def configure_optimizers(self):
        # Main optimizer: WAN model + VAE (lr=0) + CLIP (lr=0) — managed by Lightning/FSDP
        param_groups = [
            {"params": self.model.parameters(), "lr": self.cfg.lr},
            {"params": self.vae.parameters(), "lr": 0},
            {"params": self.clip.parameters(), "lr": 0},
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
