"""Coordinatewise inverse link for A-JEPA's bounded representation."""

import math

import torch
from torch import nn

from ..registry import GEOMETRY_REGISTRY


@GEOMETRY_REGISTRY.register("monotone_unwarp")
class MonotoneUnwarp(nn.Module):
    """Learn positive scales and offsets on the inverse sigmoid link, domain (0,1)."""

    def __init__(self, latent_dim):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(latent_dim))
        self.bias = nn.Parameter(torch.zeros(latent_dim))

    def forward(self, bounded):
        eps = torch.finfo(bounded.dtype).eps
        return torch.logit(bounded, eps=eps) * self.log_scale.exp() + self.bias

    def inverse(self, z):
        return ((z - self.bias) * (-self.log_scale).exp()).sigmoid()


@GEOMETRY_REGISTRY.register("smooth_monotone_unwarp")
class SmoothMonotoneUnwarp(nn.Module):
    """Bounded residual-logit link. The linear path retains slope in clipped tails."""

    def __init__(self, latent_dim, delta=0.01):
        super().__init__()
        if not 0 < delta < 0.5:
            raise ValueError("Margin must be between zero and one half")
        self.delta = delta
        self.beta = nn.Parameter(torch.zeros(latent_dim))
        self.log_scale = nn.Parameter(torch.zeros(latent_dim))
        self.bias = nn.Parameter(torch.zeros(latent_dim))

    def forward(self, bounded):
        # A scalar constant avoids CPU-to-device copies during graph capture.
        normalizer = math.log((1 - self.delta) / self.delta)
        curved = torch.logit(bounded.clamp(self.delta, 1 - self.delta)) / normalizer
        # Retain slope in finite precision even for saturated learned gates.
        gate = self.beta.sigmoid().clamp(max=0.98)
        core = (1 - gate) * (2 * bounded - 1) + gate * curved.clamp(-1, 1)
        scale = self.log_scale.clamp(-2.0, 0.0).exp()
        return scale * core + (1 - scale) * self.bias.tanh()

    def inverse(self, z):
        lo, hi = torch.zeros_like(z), torch.ones_like(z)
        for _ in range(48):
            mid = (lo + hi) * 0.5
            below = self(mid) < z
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        return (lo + hi) * 0.5
