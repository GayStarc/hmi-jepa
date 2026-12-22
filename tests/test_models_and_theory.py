"""Tests for model interfaces, Theorem 1 optimality, Theorem 2 bounds, and anti-leakage splits."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hmi_jepa import ENCODER_REGISTRY, REGULARIZER_REGISTRY
from hmi_jepa.models.transport import (
    HMISparseTransport,
    compute_hmi0_violation_and_gate,
    exact_linear_bayes_transport,
)
from hmi_jepa.pipelines.train_pipeline import split_fork_indices


@pytest.mark.parametrize("enc_name", ["vanilla_cnn", "coord_cnn", "patch_vit_tiny", "pixel_ae"])
def test_all_encoders_forward(enc_name: str) -> None:
    enc = ENCODER_REGISTRY.build(enc_name, latent_dim=64)
    x = torch.rand(4, 3, 64, 64)
    z = enc(x)
    assert z.shape == (4, 64)


@pytest.mark.parametrize("reg_name", ["sigreg", "sigreg_idm", "sadl", "a_jepa", "fork_lookback"])
def test_all_regularizers_forward(reg_name: str) -> None:
    reg = REGULARIZER_REGISTRY.build(reg_name, latent_dim=32, action_dim=2)
    z0 = torch.randn(16, 32)
    a = torch.randn(16, 2)
    z1 = torch.randn(16, 32)
    out = reg(z0, a, z1)
    assert "total_reg" in out and torch.isfinite(out["total_reg"])


def test_theorem1_exact_bayes_linear_transport_dominates_cwm() -> None:
    rng = np.random.default_rng(0)
    n, d = 2000, 4
    # Cross-channel + sign-flip residual coupling (violates rigid CWM K=I)
    true_k = np.array(
        [
            [-0.8, 0.2, 0.0, 0.0],
            [0.0, -0.7, 0.3, 0.0],
            [0.9, 0.0, 0.0, 0.0],
            [0.0, 0.9, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    r_a = rng.normal(0.0, 1.0, size=(n, d))
    r_b = r_a @ true_k.T + rng.normal(0.0, 0.15, size=(n, d))

    k_star = exact_linear_bayes_transport(r_a, r_b)
    assert np.allclose(k_star, true_k, atol=0.06)

    risk_kstar = float(np.mean(np.sum((r_b - r_a @ k_star.T) ** 2, axis=-1)))
    risk_cwm = float(np.mean(np.sum((r_b - r_a) ** 2, axis=-1)))
    risk_fac = float(np.mean(np.sum(r_b ** 2, axis=-1)))
    assert risk_kstar < min(risk_cwm, risk_fac)


def test_theorem2_lvar_lower_bound_and_gate_limits() -> None:
    rng = np.random.default_rng(1)
    # Random joint coupling (r_a, r_b): verify E||r_b - r_a||^2 / E||r_b||^2 >= sum (sigma_b - sigma_a)^2 / sum sigma_b^2
    n, d = 4000, 4
    r_a = rng.normal(0.0, 1.0, size=(n, d)) * np.array([1.0, 0.8, 1.2, 0.5])
    r_b = 0.4 * r_a + rng.normal(0.0, 0.6, size=(n, d)) * np.array([0.1, 1.4, 0.2, 0.9])
    sig_a = torch.tensor(r_a.std(axis=0), dtype=torch.float32).unsqueeze(0)
    sig_b = torch.tensor(r_b.std(axis=0), dtype=torch.float32).unsqueeze(0)
    l_var, _ = compute_hmi0_violation_and_gate(sig_a, sig_b, eps0=1e-9)
    rho_rr = float(np.mean(np.sum((r_b - r_a) ** 2, axis=-1)) / np.mean(np.sum(r_b ** 2, axis=-1)))
    assert float(l_var.item()) <= rho_rr + 1e-4

    # Gate limits: Hit->No (sigma_b -> 0 => k -> 0) and Additive (sigma_b == sigma_a >> sqrt(tau) => k -> 1)
    _, k_hit_no = compute_hmi0_violation_and_gate(torch.tensor([[1.0, 1.0]]), torch.tensor([[1e-5, 1e-5]]), tau=1e-3)
    assert float(k_hit_no.max().item()) < 1e-4
    _, k_add = compute_hmi0_violation_and_gate(torch.tensor([[1.0, 1.0]]), torch.tensor([[1.0, 1.0]]), tau=1e-3)
    assert float(k_add.min().item()) > 0.99


def test_hmi_sparse_zero_initialization_matches_hmi0() -> None:
    model = HMISparseTransport(target_dim=4, latent_dim=16, action_dim=2, tau_gate=1e-3)
    z = torch.randn(8, 16)
    a = torch.randn(8, 2)
    b = torch.randn(8, 2)
    r = torch.randn(8, 4)
    sa = torch.rand(8, 4) + 0.1
    sb = torch.rand(8, 4) + 0.1
    delta, info = model.transport(z, a, b, r, sa, sb)
    assert torch.allclose(delta, info["k_gate"] * r, atol=1e-6)


def test_fork_split_strictly_disjoint() -> None:
    ids = np.arange(100)
    tr, va = split_fork_indices(ids, val_frac=0.15)
    assert len(tr) + len(va) == 100
    assert set(tr).isdisjoint(set(va))
