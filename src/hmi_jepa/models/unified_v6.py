"""Frozen single-event M4 anchor with a history-dependent disturbance correction."""

import torch
from torch import nn

from ..registry import CONTROLLER_REGISTRY
from .belief_v5 import AmortizedT2ZSubspaceController
from .intent import SubspaceHMIINTACTDirect


@CONTROLLER_REGISTRY.register("unified_hmi_v6")
class UnifiedHMI(AmortizedT2ZSubspaceController):
    """Episode state is (precision, weighted estimate, last controllable position).

    The observer processes the previous transition at its own parent. The spatial
    discount compares consecutive *planning* positions. No cross-episode memory.
    """

    def __init__(self, target_dim, action_dim, intent_dim=16, hidden_dim=96, action_limit=1.0):
        super().__init__(target_dim, action_dim, intent_dim, hidden_dim, action_limit)
        self.anchor = SubspaceHMIINTACTDirect(target_dim, action_dim, hidden_dim, intent_dim, action_limit)
        self.anchor.requires_grad_(False)
        self.factual_actor.load_state_dict(self.anchor.factual_actor.state_dict())
        self.factual_actor.requires_grad_(False)
        self.forgetting = nn.Linear(2 * intent_dim + 1, 1)
        nn.init.zeros_(self.forgetting.weight)
        nn.init.constant_(self.forgetting.bias, 3.0)
        with torch.no_grad():
            self.forgetting.weight[0, -1] = -0.35
        self.log_threshold = nn.Parameter(torch.tensor(-1.0))

    @torch.no_grad()
    def initialize(self, anchor, precision):
        """Reuse the trained single-step actor and invariant observer, not its output layer."""
        self.anchor.load_state_dict(anchor.state_dict())
        self.factual_actor.load_state_dict(anchor.factual_actor.state_dict())
        self.observer.load_state_dict(precision.observer.state_dict())
        self.correction[:-1].load_state_dict(precision.correction[:-1].state_dict())
        for p in self.correction[-1].parameters():
            p.zero_()
        return self

    def retention(self, u, old_u):
        shift = u - old_u
        x = torch.cat((u, shift, shift.norm(dim=-1, keepdim=True)), -1)
        return self.forgetting(x).sigmoid().clamp(1e-6, 1 - 1e-6)

    def update(self, u, estimate, p, previous=None, reset=None):
        if previous is None:
            return (p, p * estimate, u), p.new_zeros((len(p), 1))
        old_p, old_w, last = previous
        if reset is not None:
            old_p, old_w, last = (x.masked_fill(reset[:, None], 0) for x in previous)
        rho = self.retention(u, last)
        prior = rho * old_p
        total = prior + p
        weighted = rho * old_w + p * estimate
        support = prior.mean(-1, keepdim=True)
        gamma = support / (support + self.log_threshold.exp())
        return (total, weighted, u), gamma

    def refine(self, anchor, goal, state, gamma):
        p, w, u = state
        mean = w / (p + 1e-6)
        m = self.factual_actor.ctrl(goal) - u
        h = torch.cat((u, m, mean, p.log1p(), mean * m), -1)
        correction = self.correction(h).chunk(2, -1)[0]
        action = (anchor + gamma * correction).clamp(-self.limit, self.limit)
        # Preserve the exact M4 result, including individually reset rows.
        return torch.where(gamma == 0, anchor, action)

    def step(self, start, goal, action, observed, residual, sigma, previous=None, reset=None, *, parent=None):
        source = start if parent is None else parent
        anchor = self.anchor(start, goal, action, observed, residual, sigma)
        e, p = self.observe(source, action, observed, residual, sigma)
        state, gamma = self.update(self.factual_actor.ctrl(start), e, p, previous, reset)
        return self.refine(anchor, goal, state, gamma), state

    def forward(self, start, goal, action, observed, residual, sigma, previous=None, reset=None):
        return self.step(start, goal, action, observed, residual, sigma, previous, reset)
