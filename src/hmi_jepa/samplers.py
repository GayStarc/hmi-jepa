"""In-episode pseudo-pairs and label-blind exact fork acquisition."""

from itertools import combinations

import numpy as np
import torch
from torch import nn

from .models.transport import compute_hmi0_violation_and_gate
from .registry import SAMPLER_REGISTRY, TRANSPORT_REGISTRY


def assert_disjoint_parents(**partitions):
    """Compare actual parent vectors, independent of the row IDs assigned by a loader."""
    seen = {}
    for name, states in partitions.items():
        for row in np.asarray(states, dtype=np.float64):
            key = tuple(row.ravel())
            other = seen.setdefault(key, name)
            if other != name:
                raise ValueError(f"Parent shared by {other} and {name}")


@SAMPLER_REGISTRY.register("pseudo_fork")
class PseudoForkSampler:
    """Nearest distinct times in a single persistence window. No outcome or reset API."""

    def __init__(self, window=4, bandwidth=1.0, max_distance=float("inf")):
        if window < 1 or bandwidth <= 0 or max_distance <= 0:
            raise ValueError("Invalid pseudo-fork neighborhood")
        self.window, self.bandwidth, self.max_distance = window, bandwidth, max_distance

    @torch.no_grad()
    def sample(self, z, episode, time, budget):
        if budget < 1 or len(z) != len(episode) or len(z) != len(time):
            raise ValueError("Expected a positive budget and aligned episode/time indices")
        # Construct only within-episode candidates, including non-contiguous logs.
        groups = {}
        for i, e in enumerate(episode.tolist()):
            groups.setdefault(e, []).append(i)
        pairs = [
            (i, j)
            for group in groups.values()
            for i, j in combinations(group, 2)
            if 0 < abs(int(time[i]) - int(time[j])) <= self.window
        ]
        if not pairs:
            raise ValueError("No pairs in the persistence window")
        i, j = torch.tensor(pairs, device=z.device).T
        dist = (z[i] - z[j]).square().mean(-1)
        selected = torch.where(dist <= self.max_distance**2)[0]
        if len(selected) < budget:
            raise ValueError("Insufficient distinct local pairs for the requested budget")
        k = selected[dist[selected].argsort()[:budget]]
        weight = (-dist[k] / (2 * self.bandwidth**2)).exp()
        return i[k], j[k], weight


@SAMPLER_REGISTRY.register("random")
class RandomForkSampler:
    def sample(self, population, budget, generator):
        if not 0 < budget <= population:
            raise ValueError("Invalid exact fork budget")
        return torch.randperm(population, generator=generator)[:budget]


@SAMPLER_REGISTRY.register("ensemble")
class ActiveForkEnsemble(nn.Module):
    """Three independently initialized, bootstrap-fitted cross-channel heads."""

    def __init__(self, latent_dim, target_dim, action_dim, hidden_dim=32, variance_weight=0.1):
        super().__init__()
        self.heads = nn.ModuleList(
            [
                TRANSPORT_REGISTRY.build(
                    "hmi_sparse",
                    latent_dim=latent_dim,
                    target_dim=target_dim,
                    action_dim=action_dim,
                    hidden_dim=hidden_dim,
                )
                for _ in range(3)
            ]
        )
        self.variance_weight = variance_weight

    @torch.no_grad()
    def forward(self, z, a, b, residual, sigma_a, sigma_b):
        # Candidate b's outcome, residual and contact label are deliberately absent.
        shifts = torch.stack([h.transport(z, a, b, residual, sigma_a, sigma_b)[0] for h in self.heads])
        epistemic = shifts.var(0, unbiased=False).mean(-1)
        l_var, _ = compute_hmi0_violation_and_gate(sigma_a, sigma_b)
        return epistemic + self.variance_weight * l_var
