"""Coordinatewise inverse link for A-JEPA's bounded representation."""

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
