"""Factual-only noise calibration, spatial gating and mixture residual transport."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..registry import TRANSPORT_REGISTRY
from .transport import build_transport_context, compute_hmi0_violation_and_gate


def token_changes(before, after):
    """Per-location RMS innovation for BCHW feature maps or BNC patch sequences."""
    if before.ndim == 4:
        before, after = (x.flatten(2).transpose(1, 2) for x in (before, after))
    if before.ndim != 3 or before.shape != after.shape:
        raise ValueError("Expected aligned spatial maps or patch tokens")
    return (after - before).square().mean(-1).sqrt()


class SpatialResidualGate(nn.Module):
    """Predict motion energy at each token from factual contexts alone.

    Attenuate observed token innovations unsupported by the alternate command.
    Pool retention with output-specific weights learned from factual co-activation.
    """

    def __init__(self, latent_dim, action_dim, target_dim, tokens):
        super().__init__()
        self.energy = nn.Sequential(nn.Linear(latent_dim + action_dim, 64), nn.SiLU(), nn.Linear(64, tokens))
        self.register_buffer("attention", torch.full((target_dim, tokens), 1 / tokens))

    def factual_loss(self, z, a, changes):
        return F.mse_loss(self.energy(torch.cat((z, a), -1)), changes.clamp_min(1e-5).log())

    @torch.no_grad()
    def calibrate(self, changes, residual):
        def normalized(x):
            return F.normalize(x - x.mean(0), dim=0)

        correlations = normalized(residual.abs()).T @ normalized(changes)
        self.attention.copy_((correlations * 8).softmax(-1))

    def forward(self, z, a_alt, changes):
        expected = self.energy(torch.cat((z, a_alt), -1)).clamp(-12, 8).exp()
        retained = torch.minimum(expected, changes)
        weights = self.attention.T
        return (retained @ weights + 1e-6) / (changes @ weights + 1e-6)


@TRANSPORT_REGISTRY.register("hmi_0_denoised")
class DenoisedHMI0(nn.Module):
    """Subtract an estimated action-independent variance envelope before Eq. 3."""

    def __init__(
        self,
        target_dim,
        latent_dim,
        action_dim,
        tau_gate=1e-3,
        gamma=2.0,
        floor_fraction=0.85,
        spatial_tokens=0,
        **kwargs,
    ):
        super().__init__()
        if gamma <= 0 or tau_gate <= 0 or not 0 <= floor_fraction <= 1:
            raise ValueError("Invalid denoising parameters")
        self.tau_gate, self.gamma = tau_gate, gamma
        self.floor_fraction = floor_fraction
        self.register_buffer("floor_coef", torch.zeros(latent_dim + 1, target_dim))
        self.register_buffer("calibrated", torch.zeros(()))
        self.spatial = (
            SpatialResidualGate(latent_dim, action_dim, target_dim, spatial_tokens)
            if spatial_tokens
            else None
        )

    @torch.no_grad()
    def fit_floor(self, z, factual_scales, quantile=0.1):
        """Ridge fit to a low quantile of factual std² over a reference action bank [B,K,D].

        This estimates a floor proxy. Irreducible action-independent process variance
        cannot be distinguished from sensor noise without additional assumptions.
        """
        if factual_scales.ndim != 3 or factual_scales.shape[0] != z.shape[0]:
            raise ValueError("Expected a factual scale bank [B,K,D]")
        y = factual_scales.square().quantile(quantile, dim=1).clamp_min(1e-10).log()
        x = F.pad(z, (0, 1), value=1.0).double()
        ridge = torch.eye(x.size(1), device=x.device, dtype=x.dtype) * 0.01
        ridge[-1, -1] = 0
        self.floor_coef.copy_(torch.linalg.solve(x.T @ x + ridge, x.T @ y.double()))
        self.calibrated.fill_(self.floor_fraction)

    def floor_variance(self, z):
        logvar = F.linear(z, self.floor_coef[:-1].T, self.floor_coef[-1])
        return self.calibrated * logvar.clamp(-24, 12).exp()

    def transport(self, z_t, a, a_alt, r_t, sigma_a, sigma_alt, changes=None):
        # Preserve the theorem's raw marginal diagnostic, even when denoising.
        l_var, _ = compute_hmi0_violation_and_gate(sigma_a, sigma_alt)
        floor = self.floor_variance(z_t)
        va, vb = ((s.square() - floor).clamp_min(0) for s in (sigma_a, sigma_alt))
        prod = va * vb
        # Only shared excess variance contributes to covariance. The observed
        # residual still contains measurement noise, so keep total variance below.
        k = torch.where(prod > 0, prod.clamp_min(1e-30).sqrt(), 0.0) / (sigma_a.square() + self.tau_gate)
        k = k.clamp(max=1.0).pow(self.gamma)
        if self.spatial is not None:
            if changes is None:
                raise ValueError("Spatial gate requires observed token changes")
            k = k * self.spatial(z_t, a_alt, changes)
        return k * r_t, {"k_gate": k, "floor_variance": floor, "l_var": l_var}

    def forward(self, mu_alt, z_t, a, a_alt, r_t, sigma_a, sigma_alt, changes=None):
        shift, info = self.transport(z_t, a, a_alt, r_t, sigma_a, sigma_alt, changes)
        return mu_alt + shift, info


@TRANSPORT_REGISTRY.register("hmi_moe")
class MixtureTransport(DenoisedHMI0):
    """Vectorized Gaussian mixture over cross-channel transports with zero initial corrections."""

    def __init__(
        self,
        target_dim,
        latent_dim,
        action_dim,
        modes=4,
        hidden_dim=64,
        mode_std=0.35,
        inference="mean",
        **kwargs,
    ):
        super().__init__(target_dim, latent_dim, action_dim, **kwargs)
        if modes < 1 or mode_std <= 0 or inference not in ("mean", "map"):
            raise ValueError("Invalid mixture configuration")
        self.modes, self.mode_std, self.inference = modes, mode_std, inference
        self.target_dim = target_dim
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim + 6 * action_dim + 3 * target_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # Random routing breaks expert gradient symmetry even when every shift is zero.
        self.router = nn.Linear(hidden_dim, modes)
        self.corrections = nn.Linear(hidden_dim, modes * 2 * target_dim)
        nn.init.zeros_(self.corrections.weight)
        nn.init.zeros_(self.corrections.bias)
        self.register_buffer("shrinkage", torch.ones(target_dim))

    @torch.no_grad()
    def fit_shrinkage(self, anchor, raw, target):
        """Constrained least-squares shrinkage on the inner validation fold only."""
        correction = raw - anchor
        cross = (correction * (target - anchor)).sum(0)
        energy = correction.square().sum(0)
        self.shrinkage.copy_((cross / energy.clamp_min(1e-10)).clamp(0, 1))

    def transport(self, z_t, a, a_alt, r_t, sigma_a, sigma_alt, changes=None):
        base, info = super().transport(z_t, a, a_alt, r_t, sigma_a, sigma_alt, changes)
        context = build_transport_context(z_t, a, a_alt, sigma_a, sigma_alt)
        h = self.trunk(torch.cat((context, r_t), -1))
        logits = self.router(h)
        diag, nonlinear = self.corrections(h).view(-1, self.modes, 2, self.target_dim).unbind(2)
        corrections = diag * r_t[:, None] + nonlinear
        if self.inference == "map":
            weights = F.one_hot(logits.argmax(-1), self.modes).to(r_t)
        else:
            weights = logits.softmax(-1)
        correction = (weights[..., None] * corrections).sum(1)
        info.update(
            anchor=base,
            raw_correction=correction,
            logits=logits,
            mode_shifts=base[:, None] + self.shrinkage * corrections,
            diag_sq=diag.square().mean((1, 2)),
            nl_sq=nonlinear.square().mean((1, 2)),
        )
        return base + self.shrinkage * correction, info

    def compute_symmetric_loss(
        self,
        z_t,
        a,
        a_alt,
        y_a,
        y_alt,
        mu_a,
        mu_alt,
        sigma_a,
        sigma_alt,
        lambda_lin=1e-3,
        lambda_nl=1e-3,
        symmetric=True,
        *,
        weights=None,
        z_alt=None,
        changes_a=None,
        changes_b=None,
    ):
        """Use each branch's own parent and factual mean for approximate pairs."""
        ra, rb = y_a - mu_a, y_alt - mu_alt

        def direction(z, x, y, r, target, sx, sy, changes):
            shift, info = self.transport(z, x, y, r, sx, sy, changes)
            errors = (target[:, None] - info["mode_shifts"]) / self.mode_std
            logp = -0.5 * errors.square().sum(-1) - self.target_dim * math.log(
                self.mode_std * math.sqrt(2 * math.pi)
            )
            nll = -torch.logsumexp(logp + info["logits"].log_softmax(-1), dim=1)
            fit = nll / self.target_dim + (target - shift).square().mean(-1)
            return torch.stack((fit, info["diag_sq"], info["nl_sq"]), dim=-1)

        losses = direction(z_t, a, a_alt, ra, rb, sigma_a, sigma_alt, changes_a)
        if symmetric:
            losses = 0.5 * (
                losses
                + direction(z_t if z_alt is None else z_alt, a_alt, a, rb, ra, sigma_alt, sigma_a, changes_b)
            )
        if weights is None:
            avg = losses.mean(0)
        else:
            if weights.shape != (len(z_t),) or (weights < 0).any() or not weights.sum() > 0:
                raise ValueError("Expected nonnegative pair weights with positive sum")
            avg = weights @ losses / weights.sum()
        fit, lin, nl = avg.unbind()
        return dict(total=fit + lambda_lin * lin + lambda_nl * nl, fit=fit, reg_lin=lin, reg_nl=nl)
