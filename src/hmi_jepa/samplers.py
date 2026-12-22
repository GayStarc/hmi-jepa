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


@SAMPLER_REGISTRY.register("d_optimal_active")
class DOptimalActive:
    """Factual design and sequential weighted log-determinant maximization."""

    def __init__(self, ridge=0.25, quantile=0.9):
        if ridge <= 0 or not 0 < quantile <= 1:
            raise ValueError("Invalid D-optimal regularization or clipping quantile")
        self.ridge, self.quantile = ridge, quantile

    @staticmethod
    def design(z, a, b, residual, sa, sb):
        whitened = (residual / (sa + 1e-6)).clamp(-3, 3)
        x = torch.cat((z, a, b, b - a, whitened, sa, sb), -1)
        x = (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(1e-5)
        return torch.nn.functional.normalize(x, dim=-1)

    def weights(self, score):
        u = score.clamp_min(0)
        clipped = u.clamp_max(torch.quantile(u, self.quantile))
        return (clipped / (u.median() + 1e-8)).clamp(0.5, 2.5).sqrt()

    def acquire(self, design, warm, budgets, score_purchased):
        """The callback refits on its index argument only, once per round."""
        if not len(warm) or len(warm.unique()) != len(warm) or warm.min() < 0 or warm.max() >= len(design):
            raise ValueError("Invalid bootstrap indices")
        x = design.detach().double()
        inverse = torch.eye(x.size(-1), device=x.device, dtype=x.dtype) / self.ridge
        used = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        selected = []

        def add(i):
            nonlocal inverse
            row = x.index_select(0, i.view(1)).squeeze(0)
            v = inverse @ row
            inverse = inverse - torch.outer(v, v) / (1 + row @ v)
            used.index_fill_(0, i.view(1), True)
            selected.append(i)

        for i in warm:
            add(i)
        for budget in budgets:
            if not len(selected) < budget <= len(x):
                raise ValueError("Budgets must increase within the acquisition pool")
            weight = self.weights(score_purchased(torch.stack(selected)).detach())
            for _ in range(budget - len(selected)):
                leverage = ((x @ inverse) * x).sum(-1).clamp_min(0)
                add((weight * leverage.log1p()).masked_fill(used, -torch.inf).argmax())
        return torch.stack(selected)


@SAMPLER_REGISTRY.register("contrastive_pseudo_fork")
class ContrastivePseudoForkSampler:
    """Score local interventions without future frames, outcomes or resets."""

    def __init__(
        self, window=3, min_contrast=0.4, tau_z=0.15, tau_t=2.0, episode_cap=3, min_bw=0.05, max_bw=1.5
    ):
        if (
            window < 1
            or min_contrast <= 0
            or min(tau_z, tau_t) <= 0
            or episode_cap < 1
            or not 0 < min_bw <= max_bw
        ):
            raise ValueError("Invalid contrastive sampling configuration")
        self.window, self.min_contrast, self.episode_cap = window, min_contrast, episode_cap
        self.tau_z, self.tau_t, self.min_bw, self.max_bw = tau_z, tau_t, min_bw, max_bw

    @torch.no_grad()
    def sample(self, z, episode, time, budget, *, action):
        if budget < 1 or not len(z) == len(episode) == len(time) == len(action):
            raise ValueError("Expected aligned logs and a positive budget")
        groups = {}
        for i, e in enumerate(episode.tolist()):
            groups.setdefault(e, []).append(i)
        candidates = [
            (i, j, abs(int(time[i]) - int(time[j])))
            for group in groups.values()
            for i, j in combinations(group, 2)
            if 0 < abs(int(time[i]) - int(time[j])) <= self.window
        ]
        if not candidates:
            raise ValueError("No local pairs")
        i, j, gap = torch.tensor(candidates, device=z.device).T
        d2 = (z[i] - z[j]).square().mean(-1)
        contrast = (action[i] - action[j]).norm(dim=-1)
        q = contrast / (d2 + self.tau_z**2).sqrt() * torch.exp(-(gap - 1) / self.tau_t)
        eligible = torch.where(contrast >= self.min_contrast)[0]
        order = eligible[q[eligible].argsort(descending=True, stable=True)]
        counts, selected = {}, []
        for idx in order.tolist():
            e = int(episode[candidates[idx][0]])
            if counts.get(e, 0) < self.episode_cap:
                counts[e] = counts.get(e, 0) + 1
                selected.append(idx)
                if len(selected) == budget:
                    break
        if len(selected) != budget:
            raise ValueError("Insufficient distinct high-contrast local pairs")
        k = torch.tensor(selected, device=z.device)
        bw = d2[k].sqrt().median().clamp(self.min_bw, self.max_bw)
        return i[k], j[k], (-d2[k] / (2 * bw.square())).exp().clamp_min(1e-8)
