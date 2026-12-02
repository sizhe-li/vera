from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence

from einops import einsum, rearrange
from jaxtyping import Float
from torch import Tensor

from vera.models.components.backbones.dpt_config import build_dpt_config
from vera.models.components.backbones.dpt import DptWrapper
from vera.models.inverse_dynamics.jacobian.base import (
    BaseModelCfg,
    InputCommand,
    InputObservation,
    JacobianFieldInterface,
    JacobianFieldOutput,
)
from vera.models.inverse_dynamics.jacobian.registry import register_model

# The decoder pieces are re-exported for the previous import path.
from vera.models.components.decoders.vggt import (  # noqa: F401
    FeatureFusionBlock,
    ResidualConvUnit,
    VggtStyleJacobianDecoder,
    custom_interpolate,
)


@dataclass
class DptVggtFusionJacobianFieldCfg(BaseModelCfg):
    name: Literal["dpt_vggt_fusion"]
    image_size: int
    freeze_backbone: bool = True
    backbone_preset: str = "small"
    out_indices: Optional[Sequence[int]] = None
    neck_preset: Optional[str] = None
    neck_hidden_sizes: Optional[Sequence[int]] = None
    fusion_channels: int = 128
    prediction_hidden_channels: int = 64
    use_uv_coords: bool = False
    uv_fourier_frequencies: int = 10
    decoder_init_std: float | None = None
    output_scale: float = 1.0
    use_view_embedding: bool = False
    num_view_embeddings: int = 3
    view_embedding_dim: int = 32


@register_model("dpt_vggt_fusion", cfg_cls=DptVggtFusionJacobianFieldCfg)
class DptVggtFusionJacobianField(JacobianFieldInterface):
    cfg: DptVggtFusionJacobianFieldCfg

    def __init__(self, model_cfg: DptVggtFusionJacobianFieldCfg):
        super().__init__(cfg=model_cfg)

        self.command_dim = model_cfg.command_dim
        self.spatial_dim = model_cfg.spatial_dim

        dpt_config = build_dpt_config(
            image_size=model_cfg.image_size,
            backbone_preset=model_cfg.backbone_preset,
            out_indices=model_cfg.out_indices,
            neck_preset=model_cfg.neck_preset,
            neck_hidden_sizes=model_cfg.neck_hidden_sizes,
        )
        self.encoder = DptWrapper(dpt_config)

        if model_cfg.freeze_backbone and self.encoder.backbone is not None:
            for param in self.encoder.backbone.parameters():
                param.requires_grad = False

        dpt_out_channels = dpt_config.fusion_hidden_size
        self.decoder = VggtStyleJacobianDecoder(
            in_channels=dpt_out_channels,
            out_channels=self.command_dim * self.spatial_dim,
            fusion_channels=model_cfg.fusion_channels,
            prediction_hidden_channels=model_cfg.prediction_hidden_channels,
            use_uv_coords=model_cfg.use_uv_coords,
            uv_fourier_frequencies=model_cfg.uv_fourier_frequencies,
            final_init_std=model_cfg.decoder_init_std,
            use_view_embedding=model_cfg.use_view_embedding,
            num_view_embeddings=model_cfg.num_view_embeddings,
            view_embedding_dim=model_cfg.view_embedding_dim,
        )
        self.output_scale = float(model_cfg.output_scale)

    def compute_jacobian(
        self, input_obs: InputObservation
    ) -> Float[Tensor, "batch c_dim s_dim height width"]:
        rgb = input_obs.rgb
        _, _, height, width = rgb.shape
        features = [feat.contiguous() for feat in self.encoder(rgb)]
        jacobian_flat = self.decoder(
            features,
            target_hw=(height, width),
            view_ids=input_obs.view_ids,
        )
        jacobian = rearrange(
            jacobian_flat,
            "b (c_dim s_dim) h w -> b c_dim s_dim h w",
            c_dim=self.command_dim,
            s_dim=self.spatial_dim,
        )
        return jacobian * self.output_scale

    def forward(
        self,
        input_obs: InputObservation,
        input_cmd: InputCommand,
    ) -> JacobianFieldOutput:
        jacobian = self.compute_jacobian(input_obs)
        flow = einsum(
            jacobian,
            input_cmd.du,
            "b c_dim s_dim h w, b c_dim -> b s_dim h w",
        )

        return JacobianFieldOutput(jacobian=jacobian, optical_flow=flow)
