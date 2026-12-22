"""Anti-collapse regularizers and auxiliary dynamics heads (SIGReg, SADL, A-JEPA, Lookback, IDM)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import REGULARIZER_REGISTRY


def sigreg_loss(z: torch.Tensor, n_slices: int = 32) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization (SIGReg, LeJEPA/LeWM [3, 24]).

    Matches 1D random projections of latent batch z to standard N(0, 1) via characteristic function
    + moment penalty (single-hyperparameter anti-collapse).
    """
    b, d = z.shape
    if b < 4:
        return z.new_zeros(())
    proj = torch.randn(d, n_slices, device=z.device, dtype=z.dtype)
    proj = F.normalize(proj, dim=0)
    s = z @ proj  # [B, n_slices]
    # Epps-Pulley style characteristic-function test against N(0, 1) at grid points t
    t_grid = torch.linspace(-2.0, 2.0, 9, device=z.device, dtype=z.dtype)
    angles = s.unsqueeze(-1) * t_grid.view(1, 1, -1)
    emp_cos = torch.cos(angles).mean(dim=0)
    emp_sin = torch.sin(angles).mean(dim=0)
    target_cos = torch.exp(-0.5 * t_grid ** 2).view(1, -1)
    cf_err = ((emp_cos - target_cos) ** 2 + emp_sin ** 2).mean()
    # Direct mean/variance anchor for fast stabilization
    mean_err = (s.mean(dim=0) ** 2).mean()
    var_err = ((s.var(dim=0, unbiased=False) - 1.0) ** 2).mean()
    return cf_err + 0.25 * mean_err + 0.25 * var_err


def sadl_loss(z: torch.Tensor) -> torch.Tensor:
    """Supply-Demand Geometry anti-collapse regularization (SADL [38])."""
    b, d = z.shape
    if b < 4:
        return z.new_zeros(())
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(b - 1, 1)
    diag = torch.diagonal(cov)
    off_diag = cov - torch.diag(diag)
    var_loss = F.relu(1.0 - torch.sqrt(diag + 1e-4)).mean()
    cov_loss = (off_diag ** 2).sum() / d
    return var_loss + 0.05 * cov_loss


def ajepa_contrastive_loss(z: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """A-JEPA bounded coordinate uniformity / contrastive entropy regularizer [22, 41]."""
    b = z.shape[0]
    if b < 4:
        return z.new_zeros(())
    # Bounded monotone warp into (0, 1) -> captures curvature that breaks rigid CWM (Prop. 1)
    u = torch.sigmoid(z)
    u_norm = F.normalize(u - u.mean(dim=0, keepdim=True), dim=-1)
    pdist2 = torch.cdist(u_norm, u_norm, p=2).pow(2)
    mask = ~torch.eye(b, dtype=torch.bool, device=z.device)
    uniformity = torch.log(torch.exp(-pdist2[mask] / temperature).mean() + 1e-8)
    spread = F.relu(0.18 - u.std(dim=0, unbiased=False)).mean()
    return uniformity + spread


class InverseDynamicsHead(nn.Module):
    """Unsupervised Inverse-Dynamics Module (IDM): predicts a_t from [z_t, z_{t+1}]."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, z_next], dim=-1))


class LookbackHead(nn.Module):
    """Predecessor Lookback Head R_omega [42]: reconstructs z_t from [z_{t+1}, a_t]."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_next: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_next, action], dim=-1))


class BaseRegularizerBundle(nn.Module):
    """Composable regularizer bundle returning scalar loss + breakdown dictionary."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        sigreg_weight: float = 0.0,
        sadl_weight: float = 0.0,
        ajepa_weight: float = 0.0,
        lookback_weight: float = 0.0,
        idm_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.sigreg_weight = float(sigreg_weight)
        self.sadl_weight = float(sadl_weight)
        self.ajepa_weight = float(ajepa_weight)
        self.lookback_weight = float(lookback_weight)
        self.idm_weight = float(idm_weight)
        self.lookback = LookbackHead(latent_dim, action_dim) if lookback_weight > 0 else None
        self.idm = InverseDynamicsHead(latent_dim, action_dim) if idm_weight > 0 else None

    def forward(
        self,
        z_t: torch.Tensor,
        action: torch.Tensor,
        z_next: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        total = z_t.new_zeros(())
        losses: Dict[str, torch.Tensor] = {}

        if self.sigreg_weight > 0:
            l_sig = 0.5 * (sigreg_loss(z_t) + sigreg_loss(z_next))
            losses["sigreg"] = l_sig
            total = total + self.sigreg_weight * l_sig

        if self.sadl_weight > 0:
            l_sadl = 0.5 * (sadl_loss(z_t) + sadl_loss(z_next))
            losses["sadl"] = l_sadl
            total = total + self.sadl_weight * l_sadl

        if self.ajepa_weight > 0:
            l_aj = 0.5 * (ajepa_contrastive_loss(z_t) + ajepa_contrastive_loss(z_next))
            losses["ajepa"] = l_aj
            total = total + self.ajepa_weight * l_aj

        if self.lookback is not None:
            pred_z_t = self.lookback(z_next, action)
            l_lb = F.mse_loss(pred_z_t, z_t.detach())
            losses["lookback"] = l_lb
            total = total + self.lookback_weight * l_lb

        if self.idm is not None:
            pred_a = self.idm(z_t, z_next)
            l_idm = F.mse_loss(pred_a, action)
            losses["idm"] = l_idm
            total = total + self.idm_weight * l_idm

        losses["total_reg"] = total
        return losses


@REGULARIZER_REGISTRY.register("sigreg")
class SIGRegBundle(BaseRegularizerBundle):
    def __init__(self, latent_dim: int, action_dim: int, sigreg_weight: float = 0.1) -> None:
        super().__init__(latent_dim=latent_dim, action_dim=action_dim, sigreg_weight=sigreg_weight)


@REGULARIZER_REGISTRY.register("sigreg_idm")
class SIGRegIDMBundle(BaseRegularizerBundle):
    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        sigreg_weight: float = 0.1,
        lookback_weight: float = 0.1,
        idm_weight: float = 0.5,
    ) -> None:
        super().__init__(
            latent_dim=latent_dim,
            action_dim=action_dim,
            sigreg_weight=sigreg_weight,
            lookback_weight=lookback_weight,
            idm_weight=idm_weight,
        )


@REGULARIZER_REGISTRY.register("sadl")
class SADLBundle(BaseRegularizerBundle):
    def __init__(self, latent_dim: int, action_dim: int, sadl_weight: float = 0.1) -> None:
        super().__init__(latent_dim=latent_dim, action_dim=action_dim, sadl_weight=sadl_weight)


@REGULARIZER_REGISTRY.register("a_jepa")
class AJEPABundle(BaseRegularizerBundle):
    def __init__(self, latent_dim: int, action_dim: int, ajepa_weight: float = 0.2) -> None:
        super().__init__(latent_dim=latent_dim, action_dim=action_dim, ajepa_weight=ajepa_weight)


@REGULARIZER_REGISTRY.register("fork_lookback")
class ForkLookbackBundle(BaseRegularizerBundle):
    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        sigreg_weight: float = 0.05,
        lookback_weight: float = 0.2,
    ) -> None:
        super().__init__(
            latent_dim=latent_dim,
            action_dim=action_dim,
            sigreg_weight=sigreg_weight,
            lookback_weight=lookback_weight,
        )


@REGULARIZER_REGISTRY.register("a_jepa_idm")
class AJEPAIDMBundle(BaseRegularizerBundle):
    """Combine bounded-coordinate uniformity and action recovery."""
    def __init__(self, latent_dim, action_dim, ajepa_weight=.1, idm_weight=.5, **kwargs):
        super().__init__(latent_dim, action_dim, ajepa_weight=ajepa_weight, idm_weight=idm_weight, **kwargs)
