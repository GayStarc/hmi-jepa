"""Search-free visual intent bottleneck and explicit per-episode belief state."""

import torch
from torch import nn
from torch.nn import functional as F

from ..registry import CONTROLLER_REGISTRY
from .controllers import HMIINTACTDirect, _diag_gaussian_nll


class ControllableActor(nn.Module):
    def __init__(self, latent_dim, action_dim, hidden_dim, intent_dim, action_limit):
        super().__init__()
        self.ctrl = nn.Linear(latent_dim, intent_dim, bias=False)
        self.action_projection = nn.Linear(action_dim, intent_dim, bias=False)
        self.intent = nn.Linear(2 * intent_dim, hidden_dim)
        self.film = nn.Linear(latent_dim, 2 * hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * action_dim),
        )
        self.limit = action_limit

    def forward_dist(self, z, goal):
        u = self.ctrl(z)
        m = self.ctrl(goal) - u
        scale, offset = self.film(z).chunk(2, -1)
        h = self.intent(torch.cat((u, m), -1))
        mu, ls = self.head(h * (1 + scale.tanh()) + offset).chunk(2, -1)
        return mu.tanh() * self.limit, ls.clamp(-4.0, 1.0)

    def forward(self, z, goal):
        return self.forward_dist(z, goal)[0]

    def factual_loss(self, z, following, action):
        mu, ls = self.forward_dist(z, following)
        # IDM through the bottleneck. Other logged actions serve as contrastive negatives.
        m = F.normalize(self.ctrl(following - z), dim=-1)
        projected = F.normalize(self.action_projection(action), dim=-1)
        logits = m @ projected.T / 0.2
        labels = torch.arange(len(z), device=z.device)
        return _diag_gaussian_nll(mu, ls, action) + 0.1 * F.cross_entropy(logits, labels)


@CONTROLLER_REGISTRY.register("hmi_intact_subspace")
class SubspaceHMIINTACTDirect(HMIINTACTDirect):
    def __init__(self, target_dim, action_dim, hidden_dim=96, intent_dim=16, action_limit=1.0, **kwargs):
        if not 16 <= intent_dim <= 32 or intent_dim > target_dim:
            raise ValueError("Intent dimension must be 16..32 and no larger than the latent")
        super().__init__(intent_dim, action_dim, hidden_dim, action_limit)
        self.factual_actor = ControllableActor(target_dim, action_dim, hidden_dim, intent_dim, action_limit)

    def forward_dist(self, y_0, y_goal, a_0, y_obs, r_0, sigma_0):
        mu, ls = self.factual_actor.forward_dist(y_0, y_goal)
        w = self.factual_actor.ctrl.weight.detach()
        u, m, obs, r = (F.linear(v, w) for v in (y_0, y_goal - y_0, y_obs - y_0, r_0))
        sigma = F.linear(sigma_0.square(), w.square()).clamp_min(1e-10).sqrt()
        h = self.corr_net(torch.cat((u, m, a_0, r, sigma, obs, r * m), -1))
        delta = self.delta_mu_head(h)
        return (
            (mu.detach() + delta).clamp(-self.action_limit, self.action_limit),
            (ls.detach() + self.delta_log_std_head(h)).clamp(-4.0, 1.0),
            delta,
        )


@CONTROLLER_REGISTRY.register("belief_hmi_intact_direct")
class BeliefHMIINTACTDirect(HMIINTACTDirect):
    """EMA of observed innovations. Callers own the state, including reset boundaries."""

    def __init__(self, *args, decay=0.55, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0,1)")
        self.decay = decay

    def update_belief(self, residual, previous=None, reset=None):
        if previous is None:
            return residual
        updated = self.decay * previous + (1 - self.decay) * residual
        return updated if reset is None else torch.where(reset[:, None], residual, updated)

    def step(self, z, goal, action, observed, residual, sigma, previous=None, reset=None):
        belief = self.update_belief(residual, previous, reset)
        return self(z, goal, action, observed, belief, sigma), belief
