"""Closed-loop counterfactual controllers: CEM (384 cand.), INTACT-Direct (0 cand.), HMI+INTACT-Direct, Guarded A."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import CONTROLLER_REGISTRY


def _diag_gaussian_nll(mu: torch.Tensor, log_std: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    std = torch.exp(torch.clamp(log_std, min=-4.0, max=1.5))
    return 0.5 * (((target - mu) / std) ** 2 + 2.0 * torch.log(std)).sum(dim=-1).mean()


@CONTROLLER_REGISTRY.register("cem")
class CEMPlanner:
    """Cross-Entropy Method planner (384 candidates across 3 iterations x 128 samples)."""

    def __init__(
        self,
        action_dim: int,
        action_limit: float = 1.0,
        n_iters: int = 3,
        pop_size: int = 128,
        elite_frac: float = 0.15,
        **kwargs,
    ) -> None:
        self.action_dim = int(action_dim)
        self.action_limit = float(action_limit)
        self.n_iters = int(n_iters)
        self.pop_size = int(pop_size)
        self.n_elites = max(4, int(self.pop_size * elite_frac))

    @torch.no_grad()
    def plan(
        self,
        y_goal: torch.Tensor,
        score_fn: Callable[[torch.Tensor], torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """Optimize action for batch [B, target_dim] via score_fn(actions [B, K, da]) -> pred_y [B, K, d]."""
        bsz = y_goal.shape[0]
        mean = torch.zeros(bsz, self.action_dim, device=device)
        std = torch.full((bsz, self.action_dim), 0.6 * self.action_limit, device=device)

        for _ in range(self.n_iters):
            noise = torch.randn(bsz, self.pop_size, self.action_dim, device=device)
            cands = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * noise, -self.action_limit, self.action_limit)
            pred_y = score_fn(cands)
            err = ((pred_y - y_goal.unsqueeze(1)) ** 2).sum(dim=-1)  # [B, K]
            elite_idx = torch.topk(err, k=self.n_elites, dim=1, largest=False).indices
            elites = torch.gather(cands, 1, elite_idx.unsqueeze(-1).expand(-1, -1, self.action_dim))
            mean = elites.mean(dim=1)
            std = elites.std(dim=1).clamp(min=0.05)

        return torch.clamp(mean, -self.action_limit, self.action_limit)


@CONTROLLER_REGISTRY.register("intact_direct")
class INTACTDirect(nn.Module):
    """Search-free factual intent-to-action controller G_{eta_0}(y_0, m_goal) (Section 3.3, INTACT [39])."""

    def __init__(self, target_dim: int, action_dim: int, hidden_dim: int = 128, action_limit: float = 1.0, **kwargs) -> None:
        super().__init__()
        self.target_dim = int(target_dim)
        self.action_dim = int(action_dim)
        self.action_limit = float(action_limit)
        in_dim = 3 * self.target_dim  # [y_0; m_goal; y_0 * m_goal]
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden_dim, self.action_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.action_dim)

    def forward_dist(self, y_0: torch.Tensor, y_goal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        m_goal = y_goal - y_0
        inp = torch.cat([y_0, m_goal, y_0 * m_goal], dim=-1)
        h = self.net(inp)
        mu = torch.tanh(self.mu_head(h)) * self.action_limit
        log_std = torch.clamp(self.log_std_head(h), min=-4.0, max=1.0)
        return mu, log_std

    def forward(self, y_0: torch.Tensor, y_goal: torch.Tensor) -> torch.Tensor:
        mu, _ = self.forward_dist(y_0, y_goal)
        return mu

    def factual_loss(self, y_0: torch.Tensor, y_next: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        mu, log_std = self.forward_dist(y_0, y_next)
        return _diag_gaussian_nll(mu, log_std, action)


@CONTROLLER_REGISTRY.register("cwm_intact_direct")
class CWMINTACTDirect(nn.Module):
    """Rigid CWM-shifted INTACT baseline: shifts goal by -r_0 before calling factual actor."""

    def __init__(self, target_dim: int, action_dim: int, hidden_dim: int = 128, action_limit: float = 1.0, **kwargs) -> None:
        super().__init__()
        self.actor = INTACTDirect(target_dim, action_dim, hidden_dim=hidden_dim, action_limit=action_limit)

    def forward(self, y_0: torch.Tensor, y_goal: torch.Tensor, r_0: torch.Tensor) -> torch.Tensor:
        return self.actor(y_0, y_goal - r_0)


@CONTROLLER_REGISTRY.register("hmi_intact_direct")
class HMIINTACTDirect(nn.Module):
    """Search-Free Counterfactual Intent-to-Action Controller (0 candidates, Section 3.3).

    Combines a factual INTACTDirect actor trained on unpaired transitions with a zero-initialized
    residual correction head Delta G_eta(y_0, m_goal, a_0, r_0, sigma_0, m_obs, r_0 * m_goal)
    trained symmetrically on sparse coupled forks.
    """

    def __init__(self, target_dim: int, action_dim: int, hidden_dim: int = 128, action_limit: float = 1.0, **kwargs) -> None:
        super().__init__()
        self.target_dim = int(target_dim)
        self.action_dim = int(action_dim)
        self.action_limit = float(action_limit)
        self.factual_actor = INTACTDirect(target_dim, action_dim, hidden_dim=hidden_dim, action_limit=action_limit)

        # Input: [y_0, m_goal, a_0, r_0, sigma_0, m_obs, r_0 * m_goal] -> 6*d + d_a
        corr_in = 6 * self.target_dim + self.action_dim
        self.corr_net = nn.Sequential(
            nn.Linear(corr_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.delta_mu_head = nn.Linear(hidden_dim, self.action_dim)
        self.delta_log_std_head = nn.Linear(hidden_dim, self.action_dim)
        nn.init.zeros_(self.delta_mu_head.weight)
        nn.init.zeros_(self.delta_mu_head.bias)
        nn.init.zeros_(self.delta_log_std_head.weight)
        nn.init.zeros_(self.delta_log_std_head.bias)

    def forward_dist(
        self,
        y_0: torch.Tensor,
        y_goal: torch.Tensor,
        a_0: torch.Tensor,
        y_obs: torch.Tensor,
        r_0: torch.Tensor,
        sigma_0: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_mu, base_log_std = self.factual_actor.forward_dist(y_0, y_goal)
        m_goal = y_goal - y_0
        m_obs = y_obs - y_0
        inp = torch.cat([y_0, m_goal, a_0, r_0, sigma_0, m_obs, r_0 * m_goal], dim=-1)
        h = self.corr_net(inp)
        delta_mu = self.delta_mu_head(h)
        delta_log_std = self.delta_log_std_head(h)
        mu = torch.clamp(base_mu.detach() + delta_mu, -self.action_limit, self.action_limit)
        log_std = torch.clamp(base_log_std.detach() + delta_log_std, min=-4.0, max=1.0)
        return mu, log_std, delta_mu

    def forward(
        self,
        y_0: torch.Tensor,
        y_goal: torch.Tensor,
        a_0: torch.Tensor,
        y_obs: torch.Tensor,
        r_0: torch.Tensor,
        sigma_0: torch.Tensor,
    ) -> torch.Tensor:
        mu, _, _ = self.forward_dist(y_0, y_goal, a_0, y_obs, r_0, sigma_0)
        return mu

    def compute_fork_loss(
        self,
        y_0: torch.Tensor,
        a: torch.Tensor,
        a_alt: torch.Tensor,
        y_a: torch.Tensor,
        y_alt: torch.Tensor,
        r_a: torch.Tensor,
        r_alt: torch.Tensor,
        sigma_a: torch.Tensor,
        sigma_alt: torch.Tensor,
        delta_reg: float = 1e-3,
    ) -> Dict[str, torch.Tensor]:
        """Symmetric fork Gaussian NLL + 1e-3 ||Delta mu||^2 (Section 3.3)."""
        mu_alt, ls_alt, dmu_alt = self.forward_dist(y_0, y_alt, a, y_a, r_a, sigma_a)
        mu_a, ls_a, dmu_a = self.forward_dist(y_0, y_a, a_alt, y_alt, r_alt, sigma_alt)
        nll = 0.5 * (_diag_gaussian_nll(mu_alt, ls_alt, a_alt) + _diag_gaussian_nll(mu_a, ls_a, a))
        reg = 0.5 * ((dmu_alt ** 2).sum(dim=-1).mean() + (dmu_a ** 2).sum(dim=-1).mean())
        total = nll + float(delta_reg) * reg
        return {"total": total, "nll": nll, "delta_reg": reg}


@CONTROLLER_REGISTRY.register("hmi_guarded_a")
class HMIGuardedA:
    """Verifies HMI+INTACT-Direct action a* plus 32 local perturbations (sigma=0.25) using T_psi."""

    def __init__(
        self,
        direct_controller: HMIINTACTDirect,
        n_perturbations: int = 32,
        sigma: float = 0.25,
        action_limit: float = 1.0,
        **kwargs,
    ) -> None:
        self.direct_controller = direct_controller
        self.n_perturbations = int(n_perturbations)
        self.sigma = float(sigma)
        self.action_limit = float(action_limit)

    @torch.no_grad()
    def plan(
        self,
        y_0: torch.Tensor,
        y_goal: torch.Tensor,
        a_0: torch.Tensor,
        y_obs: torch.Tensor,
        r_0: torch.Tensor,
        sigma_0: torch.Tensor,
        score_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        a_star = self.direct_controller(y_0, y_goal, a_0, y_obs, r_0, sigma_0)
        bsz, da = a_star.shape
        noise = torch.randn(bsz, self.n_perturbations, da, device=a_star.device) * self.sigma
        pert = torch.clamp(a_star.unsqueeze(1) + noise, -self.action_limit, self.action_limit)
        cands = torch.cat([a_star.unsqueeze(1), pert], dim=1)  # [B, 33, da]
        pred_y = score_fn(cands)
        err = ((pred_y - y_goal.unsqueeze(1)) ** 2).sum(dim=-1)
        best_idx = torch.argmin(err, dim=1)
        return cands[torch.arange(bsz, device=a_star.device), best_idx]
