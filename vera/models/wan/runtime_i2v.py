"""WAN image-to-video methods shared by inference and training, without Lightning."""
from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

from vera.models.wan.modules.clip import clip_xlm_roberta_vit_h_14, VisionTransformer
from vera.models.wan.runtime_t2v import WanTextToVideoRuntime


class WanImageToVideoRuntimeMixin:
    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg.model.in_dim = self.cfg.vae.z_dim * 2 + 4

    @staticmethod
    def classes_to_shard():
        from vera.models.wan.modules.model import WanAttentionBlock
        from vera.models.wan.modules.t5 import T5CrossAttention, T5SelfAttention, T5Encoder
        # WanVAE_ excluded: Conv layers corrupt under FSDP wrapping for 14B
        return {WanAttentionBlock, T5CrossAttention, T5SelfAttention, T5Encoder, VisionTransformer}

    def configure_model(self):
        # Call parent's configure_model first
        super().configure_model()

        if self.cfg.model.tuned_ckpt_path is None:
            self.model.hack_embedding_ckpt()

        # Additionally initialize CLIP for image encoding (meta device to save CPU memory)
        clip, clip_transform = clip_xlm_roberta_vit_h_14(
            pretrained=False,
            return_transforms=True,
            return_tokenizer=False,
            dtype=torch.float16 if self.is_inference else self.dtype,
            device="meta",
        )
        if self.cfg.clip.ckpt_path is not None:
            clip.load_state_dict(
                torch.load(
                    self.cfg.clip.ckpt_path, map_location="cpu", weights_only=True,
                    mmap=True,
                ),
                assign=True,
            )
        if self.cfg.clip.compile:
            clip = torch.compile(clip)
        self.clip = clip
        self.clip_normalize = clip_transform.transforms[-1]

    def clip_features(self, videos):
        size = (self.clip.image_size,) * 2
        videos = rearrange(videos, "b t c h w -> (b t) c h w")
        videos = nn.functional.interpolate(
            videos, size=size, mode="bicubic", align_corners=False
        )
        videos = self.clip_normalize(videos.mul_(0.5).add_(0.5))
        # Use autocast to handle mixed-dtype CLIP weights (checkpoint may have
        # bfloat16/float32 mix from FSDP training).  Matches CLIPModel.visual().
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return self.clip.visual(videos, use_31_block=True)


class WanImageToVideoRuntime(WanImageToVideoRuntimeMixin, WanTextToVideoRuntime):
    """WAN inference model preserving the training module state-dict layout."""
