"""Precision fusion of action-conditioned, purely visual disturbance estimates."""

import torch
from torch import nn
from torch.nn import functional as F

from ..registry import CONTROLLER_REGISTRY
from .controllers import _diag_gaussian_nll
from .intent import ControllableActor


@CONTROLLER_REGISTRY.register("subspace_belief_v5")
class AmortizedT2ZSubspaceController(nn.Module):
    """Caller owns (precision, precision-weighted sum). No simulator state or probes."""

    def __init__(self, target_dim, action_dim, intent_dim=16, hidden_dim=96, action_limit=1.0, rho=1.0):
        super().__init__()
        if not 0.85 < rho <= 1 or not 16 <= intent_dim <= min(target_dim, 32):
            raise ValueError("Invalid forgetting factor or bottleneck size")
        self.rho, self.intent_dim, self.limit = rho, intent_dim, action_limit
        self.factual_actor = ControllableActor(target_dim, action_dim, hidden_dim, intent_dim, action_limit)
        self.observer = nn.Sequential(
            nn.Linear((4 + action_dim) * intent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * intent_dim),
        )
        self.correction = nn.Sequential(
            nn.Linear(5 * intent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * action_dim),
        )
        for p in self.correction[-1].parameters():
            nn.init.zeros_(p)

    def observe(self, parent, action, observed, residual, sigma):
        w = self.factual_actor.ctrl.weight
        u, r, move = (F.linear(x, w) for x in (parent, residual, observed - parent))
        uncertainty = F.linear(sigma.square(), w.square()).clamp_min(1e-10).sqrt()
        # A gain innovation reverses sign with the action. Give the network all
        # bilinear interactions, including those involving different channels.
        product = (r[:, :, None] * action[:, None, :]).flatten(1)
        x = torch.cat((u, action, r, uncertainty, move, product), -1)
        estimate, raw_precision = self.observer(x).chunk(2, -1)
        return estimate, F.softplus(raw_precision) + 1e-5

    def fuse(self, estimate, precision, previous=None, reset=None):
        weighted = precision * estimate
        if previous is not None:
            old_p, old_w = previous
            if reset is not None:
                old_p = old_p.masked_fill(reset[:, None], 0)
                old_w = old_w.masked_fill(reset[:, None], 0)
            precision = precision + self.rho * old_p
            weighted = weighted + self.rho * old_w
        return precision, weighted

    def action_dist(self, start, goal, state):
        precision, weighted = state
        mean = weighted / (precision + 1e-6)
        actor = self.factual_actor
        mu, ls = actor.forward_dist(start, goal)
        u, m = actor.ctrl(start), actor.ctrl(goal - start)
        x = torch.cat((u, m, mean, precision.log1p(), mean * m), -1)
        delta, adjustment = self.correction(x).chunk(2, -1)
        return (mu + delta).clamp(-self.limit, self.limit), (ls + adjustment).clamp(-4.0, 1.0)

    def step(self, start, goal, action, observed, residual, sigma, previous=None, reset=None, *, parent=None):
        evidence = self.observe(start if parent is None else parent, action, observed, residual, sigma)
        state = self.fuse(*evidence, previous, reset)
        return self.action_dist(start, goal, state)[0], state

    def compute_fork_loss(self, z, a, b, ya, yb, ra, rb, sa, sb):
        # Two symmetric examples. The alternate action never enters the belief
        # used to predict it. The other branch is used only for consistency.
        start = torch.cat((z, z))
        obs, goal = torch.cat((ya, yb)), torch.cat((yb, ya))
        action, target = torch.cat((a, b)), torch.cat((b, a))
        residual, sigma = torch.cat((ra, rb)), torch.cat((sa, sb))
        e, p = self.observe(start, action, obs, residual, sigma)
        one = self.fuse(e, p)
        single = _diag_gaussian_nll(*self.action_dist(start, goal, one), target)
        invariant = F.mse_loss(*e.chunk(2))
        # Simulate a subsequent uninformative observation with no action or
        # movement, or a corrupted repeat of the factual measurement.
        keep = (torch.rand_like(action[:, :1]) > 0.5).to(z)
        noise = torch.randn_like(residual) * sigma * 0.25
        e2, p2 = self.observe(
            start, action * keep, start + (obs - start + noise) * keep, (residual + noise) * keep, sigma
        )
        two = self.fuse(e2, p2, one)
        multi = _diag_gaussian_nll(*self.action_dist(start, goal, two), target)
        low_info = ((1 - keep) * p2).mean()
        return dict(
            total=0.5 * (single + multi) + 0.05 * invariant + 0.02 * low_info,
            single=single,
            multi=multi,
            invariance=invariant,
            low_info=low_info,
        )

    def history_loss(self, transitions):
        """Three consecutive logged transitions. Only the first two enter belief."""
        z, a, obs, residual, sigma = transitions
        e, p = self.observe(*(x[:, :2].flatten(0, 1) for x in transitions))
        estimates = e.reshape(len(z), 2, -1)
        precisions = p.reshape(len(z), 2, -1)
        prior = self.fuse(estimates[:, 0], precisions[:, 0])
        state = self.fuse(estimates[:, 1], precisions[:, 1], prior)
        mu, ls = self.action_dist(z[:, 2], obs[:, 2], state)
        return _diag_gaussian_nll(mu, ls, a[:, 2]) + 0.05 * F.mse_loss(*estimates.unbind(1))
