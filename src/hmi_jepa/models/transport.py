"""Residual transport operators: Rigid CWM, HMI-0 (zero-fork gating), and HMI-Sparse (Eq. 2-5)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..registry import TRANSPORT_REGISTRY


def exact_linear_bayes_transport(r_a: np.ndarray, r_b: np.ndarray, rcond: float = 1e-6) -> np.ndarray:
    """Analytical Theorem 1 closed-form MMSE linear transport K* = C_{a',a} Sigma_a^+."""
    ra = np.asarray(r_a, dtype=np.float64)
    rb = np.asarray(r_b, dtype=np.float64)
    ra_c = ra - ra.mean(axis=0, keepdims=True)
    rb_c = rb - rb.mean(axis=0, keepdims=True)
    n = max(ra.shape[0], 1)
    cov_ba = (rb_c.T @ ra_c) / n
    sigma_a = (ra_c.T @ ra_c) / n
    return cov_ba @ np.linalg.pinv(sigma_a, rcond=rcond)


def compute_hmi0_violation_and_gate(
    sigma_a: torch.Tensor,
    sigma_b: torch.Tensor,
    tau: float = 1e-3,
    eps0: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Equation (3) zero-fork factual violation detector L_hat_var and variance gate k^{0-fork}."""
    num = ((sigma_b - sigma_a) ** 2).sum(dim=-1)
    den = (sigma_b ** 2).sum(dim=-1) + eps0
    l_var = num / den
    k_gate = (sigma_b * sigma_a) / (sigma_a ** 2 + tau)
    return l_var, k_gate


def build_transport_context(
    z_t: torch.Tensor,
    a: torch.Tensor,
    a_alt: torch.Tensor,
    sigma_a: torch.Tensor,
    sigma_alt: torch.Tensor,
) -> torch.Tensor:
    """Context vector c = [z_t, a, a', a'-a, a*a', (a*a')/(a^2+0.02), |a|, sigma_a, sigma_a']."""
    diff = a_alt - a
    prod = a * a_alt
    ratio = prod / (a ** 2 + 0.02)
    return torch.cat([z_t, a, a_alt, diff, prod, ratio, torch.abs(a), sigma_a, sigma_alt], dim=-1)


@TRANSPORT_REGISTRY.register("rigid_cwm")
class RigidCWM(nn.Module):
    """Prior CWM [4]: rigid identity residual reuse (K = I)."""

    def __init__(self, target_dim: int, latent_dim: int, action_dim: int, **kwargs) -> None:
        super().__init__()
        self.target_dim = int(target_dim)

    def transport(
        self,
        z_t: torch.Tensor,
        a: torch.Tensor,
        a_alt: torch.Tensor,
        r_t: torch.Tensor,
        sigma_a: torch.Tensor,
        sigma_alt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        l_var, _ = compute_hmi0_violation_and_gate(sigma_a, sigma_alt)
        return r_t, {"l_var": l_var}

    def forward(
        self,
        mu_alt: torch.Tensor,
        z_t: torch.Tensor,
        a: torch.Tensor,
        a_alt: torch.Tensor,
        r_t: torch.Tensor,
        sigma_a: torch.Tensor,
        sigma_alt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        delta, info = self.transport(z_t, a, a_alt, r_t, sigma_a, sigma_alt)
        return mu_alt + delta, info


@TRANSPORT_REGISTRY.register("hmi_0")
class HMI0VarianceGate(nn.Module):
    """Zero-fork HMI-0 variance-gated residual transport (Theorem 2, Eq. 3)."""

    def __init__(self, target_dim: int, latent_dim: int, action_dim: int, tau_gate: float = 1e-3, **kwargs) -> None:
        super().__init__()
        self.target_dim = int(target_dim)
        self.tau_gate = float(tau_gate)

    def transport(
        self,
        z_t: torch.Tensor,
        a: torch.Tensor,
        a_alt: torch.Tensor,
        r_t: torch.Tensor,
        sigma_a: torch.Tensor,
        sigma_alt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        l_var, k_gate = compute_hmi0_violation_and_gate(sigma_a, sigma_alt, tau=self.tau_gate)
        return k_gate * r_t, {"l_var": l_var, "k_gate": k_gate}

    def forward(
        self,
        mu_alt: torch.Tensor,
        z_t: torch.Tensor,
        a: torch.Tensor,
        a_alt: torch.Tensor,
        r_t: torch.Tensor,
        sigma_a: torch.Tensor,
        sigma_alt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        delta, info = self.transport(z_t, a, a_alt, r_t, sigma_a, sigma_alt)
        return mu_alt + delta, info


@TRANSPORT_REGISTRY.register("hmi_sparse")
class HMISparseTransport(nn.Module):
    """Mode-Gated Cross-Channel Transport Head T_psi (Eq. 4-5 of main.pdf).

    T_psi(z_t, a, a', r_t) = (diag(k^{0-fork} + delta_g(c)) + A_psi(c)) r_t + delta_nl(c, r_t),
    where A_psi is full off-diagonal for d <= 6 and rank-r factorized U_psi(c) V^T for d > 6,
    and all learned residual branches are zero-initialized around k^{0-fork}.
    """

    def __init__(
        self,
        target_dim: int,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        low_rank: int = 4,
        tau_gate: float = 1e-3,
        use_cross_channel: bool = True,
        use_nonlinear: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        self.target_dim = int(target_dim)
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.low_rank = int(low_rank)
        self.tau_gate = float(tau_gate)
        self.use_cross_channel = bool(use_cross_channel)
        self.use_nonlinear = bool(use_nonlinear)
        self.full_matrix = self.target_dim <= 6

        ctx_dim = self.latent_dim + 6 * self.action_dim + 2 * self.target_dim
        self.trunk = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Diagonal gate residual delta_g(c)
        self.diag_head = nn.Linear(hidden_dim, self.target_dim)
        nn.init.zeros_(self.diag_head.weight)
        nn.init.zeros_(self.diag_head.bias)

        # Cross-channel transport A_psi(c)
        if self.use_cross_channel:
            if self.full_matrix:
                self.a_head = nn.Linear(hidden_dim, self.target_dim * self.target_dim)
                nn.init.zeros_(self.a_head.weight)
                nn.init.zeros_(self.a_head.bias)
                self.v_basis = None
            else:
                self.a_head = nn.Linear(hidden_dim, self.target_dim * self.low_rank)
                nn.init.zeros_(self.a_head.weight)
                nn.init.zeros_(self.a_head.bias)
                self.v_basis = nn.Parameter(torch.randn(self.target_dim, self.low_rank) * 0.05)
        else:
            self.a_head = None
            self.v_basis = None

        # Nonlinear residual correction delta_nl(c, r_t)
        if self.use_nonlinear:
            self.nl_head = nn.Sequential(
                nn.Linear(hidden_dim + self.target_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.target_dim),
            )
            nn.init.zeros_(self.nl_head[-1].weight)
            nn.init.zeros_(self.nl_head[-1].bias)
        else:
            self.nl_head = None

    def transport(
        self,
        z_t: torch.Tensor,
        a: torch.Tensor,
        a_alt: torch.Tensor,
        r_t: torch.Tensor,
        sigma_a: torch.Tensor,
        sigma_alt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        l_var, k_gate = compute_hmi0_violation_and_gate(sigma_a, sigma_alt, tau=self.tau_gate)
        ctx = build_transport_context(z_t, a, a_alt, sigma_a, sigma_alt)
        h = self.trunk(ctx)

        delta_g = self.diag_head(h)
        out = (k_gate + delta_g) * r_t

        a_frob_sq = z_t.new_zeros(())
        if self.use_cross_channel and self.a_head is not None:
            if self.full_matrix:
                mat = self.a_head(h).view(-1, self.target_dim, self.target_dim)
                # Zero diagonal so off-diagonal A_psi is orthogonal to delta_g
                eye = torch.eye(self.target_dim, device=mat.device, dtype=mat.dtype).unsqueeze(0)
                mat = mat * (1.0 - eye)
                cross = torch.bmm(mat, r_t.unsqueeze(-1)).squeeze(-1)
                a_frob_sq = (mat ** 2).sum(dim=(-1, -2)).mean()
            else:
                u_mat = self.a_head(h).view(-1, self.target_dim, self.low_rank)
                v_r = r_t @ self.v_basis  # [B, R]
                cross = torch.bmm(u_mat, v_r.unsqueeze(-1)).squeeze(-1)
                a_frob_sq = (u_mat ** 2).sum(dim=(-1, -2)).mean() * (self.v_basis ** 2).sum()
            out = out + cross

        if self.use_nonlinear and self.nl_head is not None:
            delta_nl = self.nl_head(torch.cat([h, r_t], dim=-1))
            out = out + delta_nl
            nl_sq = (delta_nl ** 2).sum(dim=-1).mean()
        else:
            delta_nl = torch.zeros_like(r_t)
            nl_sq = z_t.new_zeros(())

        diag_sq = (delta_g ** 2).sum(dim=-1).mean()
        return out, {
            "l_var": l_var,
            "k_gate": k_gate,
            "diag_sq": diag_sq,
            "a_frob_sq": a_frob_sq,
            "nl_sq": nl_sq,
        }

    def forward(
        self,
        mu_alt: torch.Tensor,
        z_t: torch.Tensor,
        a: torch.Tensor,
        a_alt: torch.Tensor,
        r_t: torch.Tensor,
        sigma_a: torch.Tensor,
        sigma_alt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        delta, info = self.transport(z_t, a, a_alt, r_t, sigma_a, sigma_alt)
        return mu_alt + delta, info

    def compute_symmetric_loss(
        self,
        z_t: torch.Tensor,
        a: torch.Tensor,
        a_alt: torch.Tensor,
        y_a: torch.Tensor,
        y_alt: torch.Tensor,
        mu_a: torch.Tensor,
        mu_alt: torch.Tensor,
        sigma_a: torch.Tensor,
        sigma_alt: torch.Tensor,
        lambda_lin: float = 1e-3,
        lambda_nl: float = 1e-3,
        symmetric: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Equation (5): symmetric bidirectional shrinkage-regularized transport loss."""
        r_a = y_a - mu_a
        pred_alt, info_fwd = self.forward(mu_alt, z_t, a, a_alt, r_a, sigma_a, sigma_alt)
        loss_fwd = ((pred_alt - y_alt) ** 2).sum(dim=-1).mean()

        if symmetric:
            r_alt = y_alt - mu_alt
            pred_a, info_bwd = self.forward(mu_a, z_t, a_alt, a, r_alt, sigma_alt, sigma_a)
            loss_bwd = ((pred_a - y_a) ** 2).sum(dim=-1).mean()
            fit_loss = 0.5 * (loss_fwd + loss_bwd)
            reg_lin = 0.5 * (info_fwd["diag_sq"] + info_fwd["a_frob_sq"] + info_bwd["diag_sq"] + info_bwd["a_frob_sq"])
            reg_nl = 0.5 * (info_fwd["nl_sq"] + info_bwd["nl_sq"])
        else:
            fit_loss = loss_fwd
            reg_lin = info_fwd["diag_sq"] + info_fwd["a_frob_sq"]
            reg_nl = info_fwd["nl_sq"]

        total = fit_loss + float(lambda_lin) * reg_lin + float(lambda_nl) * reg_nl
        return {"total": total, "fit": fit_loss, "reg_lin": reg_lin, "reg_nl": reg_nl}
