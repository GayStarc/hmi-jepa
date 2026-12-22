"""Visual JEPA World Model with factual predictor, detached heteroscedastic variance head, and readout probes."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import ENCODER_REGISTRY, REGULARIZER_REGISTRY, GEOMETRY_REGISTRY


class _MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VisualJEPAWorldModel(nn.Module):
    """End-to-end 64x64 Visual JEPA World Model (Section 3.3 of main.pdf).

    Components:
      - Visual encoder E_theta(o_t) -> z_t
      - Latent factual dynamics predictor mu_hat_z(z_t, a_t)
      - Detached heteroscedastic variance head sigma_hat_z(z_t, a_t)
      - Regularizer bundle (SIGReg / SADL / A-JEPA / Lookback / IDM)
      - Frozen linear state readout probe + readout factual predictor & variance head (for Rd. mode)
    """

    def __init__(
        self,
        encoder_name: str,
        encoder_kwargs: Dict,
        regularizer_name: str,
        regularizer_kwargs: Dict,
        action_dim: int,
        readout_dim: int,
        hidden_dim: int = 256,
        geometry: Optional[str] = None,
        residual_readout: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = ENCODER_REGISTRY.build(encoder_name, **encoder_kwargs)
        self.latent_dim = int(self.encoder.latent_dim)
        self.action_dim = int(action_dim)
        self.readout_dim = int(readout_dim)
        self.geometry = (GEOMETRY_REGISTRY.build(geometry, latent_dim=self.latent_dim)
                         if geometry else None)
        self.residual_readout = residual_readout
        self.is_pixel_ae = encoder_name == "pixel_ae"

        self.regularizer = REGULARIZER_REGISTRY.build(
            regularizer_name,
            latent_dim=self.latent_dim,
            action_dim=self.action_dim,
            **regularizer_kwargs,
        )

        # Residual latent dynamics predictor: z_hat_{t+1} = z_t + delta_mu(z_t, a_t)
        self.predictor_z = _MLPHead(self.latent_dim + self.action_dim, self.latent_dim, hidden_dim)
        # Detached heteroscedastic log-std head for HMI-0 zero-fork variance gating
        self.var_head_z = _MLPHead(self.latent_dim + self.action_dim, self.latent_dim, hidden_dim)

        # Frozen-feature linear readout probe & factual readout heads
        self.readout_probe = nn.Linear(self.latent_dim, self.readout_dim)
        self.predictor_rd = _MLPHead(self.latent_dim + self.action_dim, self.readout_dim, hidden_dim // 2)
        self.var_head_rd = _MLPHead(self.latent_dim + self.action_dim, self.readout_dim, hidden_dim // 2)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.coordinates(self.encoder(obs))

    def coordinates(self, raw):
        # A-JEPA regularizes sigmoid(raw). Dynamics and transport share its inverse link.
        return self.geometry(raw.sigmoid()) if self.geometry is not None else raw

    def encode_with_spatial(self, obs):
        spatial = self.encoder.encode_spatial(obs)
        if hasattr(self.encoder, "from_spatial"):
            return self.coordinates(self.encoder.from_spatial(obs, spatial)), spatial
        return self.encode(obs), spatial

    def predict_latent(self, z_t: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([z_t, action], dim=-1)
        mu = z_t + self.predictor_z(inp)
        log_std = torch.clamp(self.var_head_z(inp.detach()), min=-5.0, max=2.0)
        sigma = torch.exp(log_std)
        return mu, sigma

    def predict_readout_from_latent(self, z_t: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([z_t.detach(), action], dim=-1)
        mu = self.predictor_rd(inp)
        if self.residual_readout:
            mu = mu + self.probe_readout(z_t)
        log_std = torch.clamp(self.var_head_rd(inp), min=-5.0, max=2.0)
        sigma = torch.exp(log_std)
        return mu, sigma

    def probe_readout(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout_probe(z.detach())

    def compute_factual_loss(
        self,
        obs_t: torch.Tensor,
        action: torch.Tensor,
        obs_next: torch.Tensor,
        readout_t: Optional[torch.Tensor] = None,
        readout_next: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.is_pixel_ae:
            recon_t, z_t = self.encoder.reconstruction_loss(obs_t)
            recon_next, z_next = self.encoder.reconstruction_loss(obs_next)
            ae_loss = 0.5 * (recon_t + recon_next)
        else:
            z_t = self.encoder(obs_t)
            z_next = self.encoder(obs_next)
            ae_loss = z_t.new_zeros(())

        reg_out = self.regularizer(z_t, action, z_next)
        z_t, z_next = self.coordinates(z_t), self.coordinates(z_next)
        # Forward latent prediction MSE
        inp = torch.cat([z_t, action], dim=-1)
        mu_z = z_t + self.predictor_z(inp)
        pred_loss = F.mse_loss(mu_z, z_next)

        # Detached heteroscedastic variance NLL (Eq. 3 foundation)
        log_std_z = torch.clamp(self.var_head_z(inp.detach()), min=-5.0, max=2.0)
        var_z = torch.exp(2.0 * log_std_z) + 1e-6
        res_sq_z = (z_next.detach() - mu_z.detach()) ** 2
        var_loss_z = 0.5 * (res_sq_z / var_z + 2.0 * log_std_z).mean()

        total = pred_loss + 0.1 * var_loss_z + reg_out["total_reg"] + ae_loss

        out: Dict[str, torch.Tensor] = {
            "total": total,
            "pred_z": pred_loss,
            "var_z": var_loss_z,
            "ae_recon": ae_loss,
            **reg_out,
        }

        # Detached linear probe & readout heads (never backprop into E_theta)
        if readout_t is not None and readout_next is not None:
            probe_loss = 0.5 * (
                F.mse_loss(self.readout_probe(z_t.detach()), readout_t)
                + F.mse_loss(self.readout_probe(z_next.detach()), readout_next)
            )
            mu_rd, sigma_rd = self.predict_readout_from_latent(z_t, action)
            rd_pred_loss = F.mse_loss(mu_rd, readout_next)
            res_sq_rd = (readout_next - mu_rd.detach()) ** 2
            rd_var_loss = 0.5 * (res_sq_rd / (sigma_rd ** 2 + 1e-6) + 2.0 * torch.log(sigma_rd + 1e-6)).mean()
            out["probe_loss"] = probe_loss
            out["rd_pred_loss"] = rd_pred_loss
            out["rd_var_loss"] = rd_var_loss
            out["total"] = out["total"] + probe_loss + rd_pred_loss + 0.1 * rd_var_loss

        return out
