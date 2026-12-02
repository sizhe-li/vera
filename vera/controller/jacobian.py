"""Jacobian action solver and its controller configuration."""
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import Tensor


@dataclass
class ControllerCfg:
    lam: float = 3.0
    action_scale: float = 1.0
    clip_du: float = 1.0
    smoothing: float = 0.0
    weight_flow_thresh: float = 0.0


def tikhonov_solve(
    J: Tensor,  # [B, M, C]
    y: Tensor,  # [B, M] or [B, M, K]
    lam: float,
    eps: float = 1e-12,
) -> Tensor:
    # This controller runs in the deployment loop. Do not let tracker/model
    # NaNs or infinities reach BLAS/LAPACK, where some builds can abort instead
    # of raising a Python exception.
    J = torch.nan_to_num(J, nan=0.0, posinf=1.0e6, neginf=-1.0e6).clamp(
        -1.0e6, 1.0e6
    ).contiguous()
    y = torch.nan_to_num(y, nan=0.0, posinf=1.0e6, neginf=-1.0e6).clamp(
        -1.0e6, 1.0e6
    ).contiguous()
    if y.ndim == 2:
        y = y.unsqueeze(-1)

    device = J.device
    on_cuda = device.type == "cuda"
    if on_cuda:
        J = J.cpu()
        y = y.cpu()

    JT = J.transpose(-1, -2)
    JTJ = JT @ J
    JTy = JT @ y

    _, C, _ = JTJ.shape
    I = torch.eye(C, device=J.device, dtype=J.dtype).view(1, C, C)
    # The ridge term is lam**2: lam=5 adds 25 * I, and lam=0 is plain least squares.
    A = JTJ + (lam * lam + eps) * I
    u = torch.linalg.solve(A, JTy)

    if on_cuda:
        u = u.to(device)
    return u.squeeze(-1)


class JacobianController:
    """Pure controller: solves J u ~= y with optional weighting and smoothing."""

    def __init__(self, cfg: ControllerCfg):
        self.cfg = cfg
        self._du_prev: Tensor | None = None

    def reset(self):
        self._du_prev = None

    def solve(
        self,
        J: Tensor,
        y: Tensor,
        weights: Tensor | None = None,
        lam_override: float | None = None,
    ) -> Tuple[Tensor, Dict[str, float]]:
        if weights is not None:
            J_eff = J * weights[..., None]
            y_eff = y * weights
        else:
            J_eff, y_eff = J, y

        lam = float(self.cfg.lam if lam_override is None else lam_override)
        du = tikhonov_solve(J_eff, y_eff, lam=lam)

        if self.cfg.smoothing > 0.0 and self._du_prev is not None:
            du = self.cfg.smoothing * self._du_prev + (1.0 - self.cfg.smoothing) * du

        self._du_prev = du

        Ju = torch.bmm(J, du.unsqueeze(-1)).squeeze(-1)
        residual = Ju - y
        metrics = {
            "residual_l2": residual.norm(dim=1).mean().item(),
            "plan_l2": y.norm(dim=1).mean().item(),
            "relative_residual": (
                residual.norm(dim=1).mean() / (y.norm(dim=1).mean() + 1e-6)
            ).item(),
            "lam": lam,
        }
        return du, metrics
