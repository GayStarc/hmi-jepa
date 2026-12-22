"""Transport invariants, pseudo-fork chronology, label isolation and policy export."""

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from hmi_jepa import (
    CONTROLLER_REGISTRY,
    ENCODER_REGISTRY,
    GEOMETRY_REGISTRY,
    REGULARIZER_REGISTRY,
    SAMPLER_REGISTRY,
    TRANSPORT_REGISTRY,
)
from hmi_jepa.envs import DriftBoatEnv
from hmi_jepa.models import CounterfactualPolicy, VisualJEPAWorldModel
from hmi_jepa.models.denoised import token_changes
from hmi_jepa.models.transport import compute_hmi0_violation_and_gate
from hmi_jepa.pipelines.benchmark_data import collect_logs
from hmi_jepa.samplers import assert_disjoint_parents


def transport(name, **options):
    return TRANSPORT_REGISTRY.build(name, latent_dim=6, target_dim=3, action_dim=2, **options)


@settings(max_examples=30, deadline=None)
@given(st.floats(0.01, 3), st.floats(0.0, 3), st.floats(0.01, 2.0), st.floats(1.0, 4.0))
def test_noise_gate_is_bounded_and_matches_shared_signal_covariance(sa, sb, floor, gamma):
    gate = transport("hmi_0_denoised", gamma=gamma, floor_fraction=1.0).double()
    z = torch.zeros(3, 6, dtype=torch.double)
    gate.fit_floor(z, torch.full((3, 5, 3), np.sqrt(floor), dtype=z.dtype))
    a = torch.rand(3, 2, dtype=z.dtype)
    r = torch.randn(3, 3, dtype=z.dtype)
    s, t = torch.full_like(r, sa), torch.full_like(r, sb)
    shift, info = gate.transport(z, a, -a, r, s, t)
    expected = (
        min(1.0, np.sqrt(max(0.0, sa**2 - floor) * max(0.0, sb**2 - floor)) / (sa**2 + gate.tau_gate))
        ** gamma
    )
    torch.testing.assert_close(shift, r * expected, atol=1e-7, rtol=1e-7)
    assert ((info["k_gate"] >= 0) & (info["k_gate"] <= 1)).all()
    torch.testing.assert_close(info["l_var"], compute_hmi0_violation_and_gate(s, t)[0])


def test_factual_floor_depends_on_state_and_dimension():
    gate = transport("hmi_0_denoised", floor_fraction=1.0)
    z = torch.eye(6).repeat(20, 1)
    scales = (z[:, :3] + 1)[:, None].repeat(1, 10, 1)
    scales[:, -1] = 100
    gate.fit_floor(z, scales)
    torch.testing.assert_close(gate.floor_variance(z), (z[:, :3] + 1).square(), rtol=0.002, atol=0.002)


@pytest.mark.parametrize("name", ["coord_cnn", "patch_vit_tiny", "pixel_ae"])
def test_spatial_gate_uses_factual_token_innovations(name):
    encoder = ENCODER_REGISTRY.build(name, latent_dim=16)
    maps = encoder.encode_spatial(torch.rand(6, 3, 64, 64))
    changes = token_changes(*maps.chunk(2))
    assert changes.shape == (3, 64 if name == "patch_vit_tiny" else 16)
    gate = transport("hmi_0_denoised", spatial_tokens=changes.size(1))
    z, a, r = torch.randn(3, 6), torch.randn(3, 2), torch.ones(3, 3)
    gate.spatial.calibrate(changes, r)
    gate.spatial.factual_loss(z, a, changes).backward()
    assert gate.spatial.energy[-1].weight.grad.abs().sum() > 0
    _, quiet = gate.transport(z, a, -a, r, r, r, changes * 0)
    _, noisy = gate.transport(z, a, -a, r, r, r, changes + 100)
    assert (noisy["k_gate"] < quiet["k_gate"]).all()
    with pytest.raises(ValueError):
        gate.transport(z, a, -a, r, r, r)


def test_mixture_exact_anchor_symmetric_gradients_and_weighted_local_pairs():
    torch.manual_seed(12)
    head, gate = transport("hmi_moe"), transport("hmi_0_denoised")
    z, z2 = torch.randn(2, 8, 6)
    a, b = torch.randn(2, 8, 2)
    ya, yb, ma, mb = torch.randn(4, 8, 3)
    sa, sb = torch.rand(2, 8, 3) + 0.1
    args = (mb, z, a, b, ya - ma, sa, sb)
    pred, info = head(*args)
    torch.testing.assert_close(pred, gate(*args)[0], atol=0, rtol=0)
    assert info["mode_shifts"].shape == (8, 4, 3)
    w = torch.rand(8)
    w[-1] = 0
    loss = head.compute_symmetric_loss(z, a, b, ya, yb, ma, mb, sa, sb, z_alt=z2, weights=w)["total"]
    rev = head.compute_symmetric_loss(z2, b, a, yb, ya, mb, ma, sb, sa, z_alt=z, weights=w)["total"]
    torch.testing.assert_close(loss, rev)
    loss.backward()
    grads = head.corrections.weight.grad.view(4, -1)
    assert (grads.abs().sum(1) > 0).all() and not torch.allclose(grads[0], grads[1])
    yb[-1] += 100
    other = head.compute_symmetric_loss(z, a, b, ya, yb, ma, mb, sa, sb, z_alt=z2, weights=w)["total"]
    torch.testing.assert_close(loss, other)
    with pytest.raises(ValueError):
        head.compute_symmetric_loss(z, a, b, ya, yb, ma, mb, sa, sb, weights=w * 0)


def test_mixture_learns_two_distinct_bifurcations_without_oracle_routing():
    torch.manual_seed(5)
    head = transport("hmi_moe", modes=2, mode_std=0.2)
    z, a, r = torch.zeros(32, 6), torch.zeros(32, 2), torch.zeros(32, 3)
    target = torch.cat((r[:16] + 1, r[16:] - 1))
    opt = torch.optim.Adam(head.parameters(), lr=0.01)
    for _ in range(100):
        loss = head.compute_symmetric_loss(z, a, a, r, target, r, r, r + 1, r + 1, symmetric=False)["total"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    _, info = head.transport(z, a, a, r, r + 1, r + 1)
    modes = info["mode_shifts"][0, :, 0].sort().values
    assert modes[0] < -0.8 and modes[1] > 0.8


def test_logs_never_restore_and_persistence_is_local(monkeypatch):
    env = DriftBoatEnv()
    monkeypatch.setattr(env, "restore_snapshot", lambda *args: pytest.fail("illegal restore"))
    draws = []
    step = env.step_with_disturbance

    def record(a, eps, **kwargs):
        draws.append(eps)
        return step(a, eps, **kwargs)

    monkeypatch.setattr(env, "step_with_disturbance", record)
    logs = collect_logs(env, np.random.default_rng(21), 3, 4, "cpu")
    assert np.array_equal(draws[0], draws[3]) and not np.array_equal(draws[3], draws[4])
    assert np.array_equal(logs.following[0], logs.states[1])
    sampler = SAMPLER_REGISTRY.build("pseudo_fork", window=2, max_distance=1.0)
    i, j, w = sampler.sample(torch.tensor(logs.states), logs.episode, logs.time, 7)
    assert np.all(logs.episode[i] == logs.episode[j])
    assert np.all((logs.time[j] - logs.time[i]) <= 2) and (i < j).all()
    assert (w > 0).all() and (w[1:] <= w[:-1]).all()
    with pytest.raises(ValueError):
        sampler.sample(torch.randn(4, 2), np.arange(4), np.zeros(4), 1)


@pytest.mark.parametrize(
    "left,right", [("train", "test"), ("train", "val"), ("val", "test"), ("factual", "test")]
)
def test_shared_physical_parents_rejected_even_with_different_ids(left, right):
    with pytest.raises(ValueError, match="Parent shared"):
        assert_disjoint_parents(**{left: [[0.0, 1.0], [2.0, 3.0]], right: [[2.0, 3.0]]})


def test_active_epistemic_detects_equal_variance_sign_and_cross_channel_changes():
    ensemble = SAMPLER_REGISTRY.build("ensemble", latent_dim=6, target_dim=3, action_dim=2)
    assert len(ensemble.heads) == 3
    # Inject known hypotheses (+I, sign reversal, channel transfer) with identical marginal scales.
    with torch.no_grad():
        ensemble.heads[1].diag_head.bias[0] = -2.0
        ensemble.heads[2].a_head.bias[3] = 1.0
    z, a, s = torch.zeros(2, 6), torch.ones(2, 2), torch.ones(2, 3)
    residual = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    score = ensemble(z, a, -a, residual, s, s)
    assert score[0] > 0 and score[1] == 0
    assert compute_hmi0_violation_and_gate(s, s)[0].sum() == 0
    assert not score.requires_grad


def test_subspace_idm_contrast_film_and_no_privileged_probe():
    actor = CONTROLLER_REGISTRY.build("hmi_intact_subspace", target_dim=32, action_dim=2)
    z, goal = torch.randn(2, 10, 32)
    a = torch.randn(10, 2)
    actor.factual_actor.factual_loss(z, goal, a).backward()
    for part in ("ctrl", "action_projection", "film"):
        assert getattr(actor.factual_actor, part).weight.grad.norm() > 0
    pred = actor(z, goal, a, z, goal - z, torch.ones_like(z))
    torch.testing.assert_close(pred, actor.factual_actor(z, goal))
    world = make_world()

    class Forbidden(nn.Module):
        def forward(self, *args):
            pytest.fail("Feature policy accessed a privileged readout")

    world.readout_probe = world.predictor_rd = world.var_head_rd = Forbidden()
    policy = CounterfactualPolicy(world, controller=actor)
    rgb = torch.rand(10, 3, 64, 64)
    assert policy(rgb, a, rgb, rgb).abs().max() <= 1


def test_belief_explicit_episode_reset_and_temporal_isolation():
    model = CONTROLLER_REGISTRY.build("belief_hmi_intact_direct", target_dim=3, action_dim=2, decay=0.75)
    now, previous = torch.ones(2, 3), torch.zeros(2, 3)
    updated = model.update_belief(now, previous, torch.tensor([True, False]))
    torch.testing.assert_close(updated[0], now[0])
    torch.testing.assert_close(updated[1], now[1] * 0.25)
    assert model.update_belief(now) is now and previous.sum() == 0


def test_unwarp_restores_additivity_and_idm_shapes_geometry():
    unwarp = GEOMETRY_REGISTRY.build("monotone_unwarp", latent_dim=6).double()
    x = torch.linspace(-3.0, 3.0, 90, dtype=torch.double).view(-1, 6)
    with torch.no_grad():
        unwarp.log_scale.uniform_(-2, 2)
        unwarp.bias.normal_()
    y = unwarp(x.sigmoid())
    assert (y.diff(dim=0) > 0).all()
    torch.testing.assert_close(unwarp.inverse(y), x.sigmoid())
    torch.testing.assert_close(
        unwarp((x + 1).sigmoid()) - y, unwarp((x + 2).sigmoid()) - unwarp((x + 1).sigmoid())
    )
    reg = REGULARIZER_REGISTRY.build("a_jepa_idm", latent_dim=6, action_dim=2)
    z = torch.randn(20, 6, requires_grad=True)
    result = reg(z, torch.randn(20, 2), torch.randn_like(z))
    assert {"ajepa", "idm"} <= result.keys()
    result["total_reg"].backward()
    assert torch.isfinite(z.grad).all() and z.grad.norm() > 0


def make_world():
    return VisualJEPAWorldModel(
        "coord_cnn", dict(latent_dim=32, base_channels=8), "sigreg", {}, 2, 3, hidden_dim=32
    )


@pytest.mark.parametrize("kind", ["moe", "subspace", "belief"])
def test_policy_export_latency_and_batch_equivalence(kind):
    wm = make_world()
    rgb = torch.rand(3, 3, 64, 64)
    act = torch.randn(3, 2)
    inputs = (rgb, act, rgb.flip(-1), rgb.flip(-2))
    if kind == "moe":
        head = TRANSPORT_REGISTRY.build(
            "hmi_moe", target_dim=3, latent_dim=32, action_dim=2, spatial_tokens=16
        )
        policy = CounterfactualPolicy(wm, transport=head, readout_mode="readout")
        inputs = (*inputs[:3], -act)
    else:
        name = "hmi_intact_subspace" if kind == "subspace" else "belief_hmi_intact_direct"
        policy = CounterfactualPolicy(
            wm, controller=CONTROLLER_REGISTRY.build(name, target_dim=32, action_dim=2)
        )
        if kind == "belief":
            inputs = (*inputs, torch.randn(3, 32), torch.tensor([True, False, True]))
    policy.eval()
    with torch.no_grad():
        expected = policy(*inputs)
        exported = torch.export.export(policy, inputs).module()
        torch.testing.assert_close(exported(*inputs), expected)
        single = policy(*(x[:1] for x in inputs))
        if kind == "belief":
            torch.testing.assert_close(single, tuple(x[:1] for x in expected))
        else:
            torch.testing.assert_close(single, expected[:1])
    metrics = policy.benchmark(inputs, n_iters=2, n_warmup=1)
    assert len(metrics) == 4 and min(metrics.values()) > 0


def test_per_dimension_validation_shrinkage_is_constrained_projection():
    moe = transport("hmi_moe")
    anchor = torch.randn(64, 3)
    raw = anchor + torch.randn_like(anchor)
    target = anchor + (raw - anchor) * torch.tensor([-1.0, 0.45, 2.0])
    moe.fit_shrinkage(anchor, raw, target)
    torch.testing.assert_close(moe.shrinkage, torch.tensor([0.0, 0.45, 1.0]))
    pred = anchor + moe.shrinkage * (raw - anchor)
    for other in (anchor, raw):
        assert ((pred - target).square().mean(0) <= (other - target).square().mean(0) + 1e-6).all()


def test_active_order_does_not_read_unpurchased_outcomes():
    from copy import deepcopy

    from hmi_jepa.pipelines.benchmark_data import Pairs
    from hmi_jepa.pipelines.benchmark_training import active_order

    wm = make_world()
    z = torch.rand(24, 32)
    a, b = torch.randn(2, 24, 2)
    ya, yb, ma, mb, sa, sb = torch.rand(6, 24, 3)
    changes = torch.rand(24, 16)
    data = Pairs(z, a, b, ya, yb, ma, mb, sa, sb, changes, changes, z, torch.ones(24))
    poisoned = deepcopy(data)
    poisoned.yb[6:] = float("nan")
    poisoned.cb[6:] = float("nan")
    cfg = {
        "eval": {"warm_start": 6, "budgets": [8, 16]},
        "train": {"head_steps": 3, "lr": 0.002},
        "samplers": {"ensemble": {}},
    }

    def ranked(pool):
        torch.manual_seed(42)
        return active_order(cfg, wm, pool, torch.arange(24))

    order = ranked(data)
    assert torch.equal(order, ranked(poisoned))
    assert torch.equal(order[:6], torch.arange(6))
    assert len(order.unique()) == 24
