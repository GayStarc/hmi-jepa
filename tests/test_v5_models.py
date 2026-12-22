"""Physical invariants, caller-owned Bayesian state and export boundaries."""

import gc

from hypothesis import given, settings, strategies as st
import pytest
import torch
from torch import nn

from hmi_jepa import GEOMETRY_REGISTRY, TRANSPORT_REGISTRY, CONTROLLER_REGISTRY
from hmi_jepa.eval import measure_latency_ms
from hmi_jepa.models import CounterfactualPolicy, VisualJEPAWorldModel


@pytest.fixture(autouse=True, scope="module")
def small_models():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(threads)


def mixture(d=3, **kwargs):
    return TRANSPORT_REGISTRY.build("hmi_moe_v5", target_dim=d, latent_dim=8, action_dim=2, **kwargs)


def belief(**kwargs):
    return CONTROLLER_REGISTRY.build("subspace_belief_v5", target_dim=16, action_dim=2, **kwargs)


@pytest.mark.parametrize("d", [2, 6, 7, 32])
def test_zero_initialization_and_zero_diagonal_even_after_updates(d):
    torch.manual_seed(9)
    head = mixture(d, rank=3, spatial_tokens=5)
    base = TRANSPORT_REGISTRY.build(
        "hmi_0_denoised", target_dim=d, latent_dim=8, action_dim=2, spatial_tokens=5
    )
    z, a, r = torch.randn(10, 8), torch.randn(10, 2), torch.randn(10, d)
    head.fit_floor(z, torch.rand(10, 12, d))
    base.load_state_dict({k: v for k, v in head.state_dict().items() if k in base.state_dict()})
    args = (r, z, a, -a, r, torch.rand_like(r), torch.rand_like(r), torch.rand(10, 5))
    pred, info = head(*args)
    assert torch.equal(pred, base(*args)[0])
    assert not info["branches"].count_nonzero()
    assert (info["log_std"].exp() >= 0.06).all() and (info["log_std"].exp() <= 2).all()
    raw = torch.randn(1, 4, d, head.rank).expand(d, -1, -1, -1)
    mat = head.cross_apply(raw, torch.eye(d)).transpose(0, 1)
    assert torch.count_nonzero(mat.diagonal(dim1=-2, dim2=-1)) == 0
    assert mat.abs().sum() > 0
    if d > 6:
        assert (torch.linalg.matrix_rank(mat) <= 3).all()


def test_no_to_hit_unseen_bilinear_impulse_learned_off_diagonal():
    # An input innovation is present only in the agent coordinate. Contact
    # transfers it to the object with the sign of the alternate command.
    torch.manual_seed(21)
    head = mixture(2, hidden_dim=32)
    opt = torch.optim.Adam(head.parameters(), lr=0.006)
    z = torch.zeros(512, 8)
    b = torch.zeros(512, 2)
    b[:, 0] = torch.randint(0, 2, (512,)).float() * 2 - 1
    a = torch.zeros_like(b)
    ra = torch.randn(512, 2)
    ra[:, 1] = 0
    rb = torch.stack((ra[:, 0], 0.8 * b[:, 0] * ra[:, 0]), 1)
    args = (
        z,
        a,
        b,
        ra,
        rb,
        torch.zeros_like(ra),
        torch.zeros_like(ra),
        torch.ones_like(ra),
        torch.ones_like(ra),
    )
    for _ in range(100):
        loss = head.compute_symmetric_loss(*(x[:384] for x in args))
        opt.zero_grad()
        loss["total"].backward()
        opt.step()
    shift, info = head.transport(z, a, b, ra, args[-1], args[-1])

    def mse(x):
        return (x[384:, 1] - rb[384:, 1]).square().mean()

    assert mse(shift) < 0.05 and mse(shift) < 0.1 * mse(shift - info["branches"][..., 1])
    assert info["log_std"].std() > 0 and head.route_scale.weight.grad.norm() > 0


def test_branch_validation_projection_and_symmetric_heteroscedastic_loss():
    head = mixture()
    branches = torch.eye(3).view(3, 1, 3).expand(3, 3, 3)
    anchor = torch.randn(3, 3)
    target = anchor + torch.tensor([[-1.0], [0.72], [1.2]])
    head.fit_shrinkage(anchor, branches, target, ridge=0.0)
    torch.testing.assert_close(head.shrinkage, torch.tensor([[0.0, 0.72, 1.0]]).expand(3, -1))
    z = torch.randn(8, 8)
    a, b = torch.randn(2, 8, 2)
    y, x, m, n, s, t = torch.rand(6, 8, 3)
    f = head.compute_symmetric_loss(z, a, b, y, x, m, n, s, t)
    g = head.compute_symmetric_loss(z, b, a, x, y, n, m, t, s)
    torch.testing.assert_close(f, g)
    f["total"].backward()
    assert head.route_scale.weight.grad[4:].abs().sum() > 0


@given(st.floats(min_value=0.86, max_value=1.0), st.floats(min_value=1e-5, max_value=10.0))
@settings(deadline=None, max_examples=12)
def test_precision_update_reset_and_informative_prior(rho, confidence):
    actor = belief(rho=rho).double()
    p = torch.full((2, 16), confidence, dtype=torch.double)
    e = torch.ones_like(p)
    old = actor.fuse(e, p)
    now = actor.fuse(-e, p * 0.001, old, torch.tensor([False, True]))
    torch.testing.assert_close(now[0][0], (rho + 0.001) * p[0])
    torch.testing.assert_close(now[1][0], (rho - 0.001) * p[0])
    torch.testing.assert_close(now[1][1], -0.001 * p[1])
    assert torch.equal(old[1], e * p)
    assert (now[1][0] / now[0][0] > 0.99).all()


def test_learned_observer_demodulates_opposite_gain_actions():
    torch.manual_seed(7)
    actor = belief()
    with torch.no_grad():
        actor.factual_actor.ctrl.weight.copy_(torch.eye(16))
    # Train only this synthetic observer against a known gain to isolate the
    # identification mechanism. Benchmark training never receives this label.
    opt = torch.optim.Adam(actor.observer.parameters(), lr=0.004)
    z = torch.zeros(96, 16)

    def evidence(gain, sign):
        action = torch.stack((sign, torch.zeros_like(sign)), 1)
        r = torch.zeros_like(z)
        r[:, 0] = gain * sign
        e, p = actor.observe(z, action, r, r, torch.ones_like(z))
        return e, p, r

    for _ in range(100):
        gain = torch.rand(96) * 2 - 1
        e, p, _ = evidence(gain, torch.randn(96).sign())
        opt.zero_grad()
        ((e[:, 0] - gain).square().mean()).backward()
        opt.step()
    gain = torch.linspace(-0.85, 0.85, 96)
    e1, p1, r1 = evidence(gain, torch.ones_like(gain))
    e2, p2, r2 = evidence(gain, -torch.ones_like(gain))
    assert p1.min() > 0 and p2.min() > 0
    p, w = actor.fuse(e2, p2, actor.fuse(e1, p1))
    fused = w[:, 0] / (p[:, 0] + 1e-6)
    ema = (r1 + r2)[:, 0] / 2
    assert ema.count_nonzero() == 0
    assert (fused - gain).square().mean() < 0.02 * (ema - gain).square().mean()


def test_factual_anchor_and_gradients_from_two_step_objective():
    actor = belief()
    z, ya, yb, ra, rb, sa, sb = torch.rand(7, 12, 16)
    a, b = torch.rand(2, 12, 2)
    command, state = actor.step(z, yb, a, ya, ra, sa)
    assert torch.equal(command, actor.factual_actor(z, yb))
    assert state[0].min() > 0
    losses = actor.compute_fork_loss(z, a, b, ya, yb, ra, rb, sa, sb)
    losses["total"].backward()
    assert actor.correction[-1].weight.grad.norm() > 0
    assert actor.observer[-1].weight.grad[:16].norm() > 0
    assert actor.observer[-1].weight.grad[16:].norm() > 0
    rev = actor.compute_fork_loss(z, b, a, yb, ya, rb, ra, sb, sa)
    torch.testing.assert_close(losses["invariance"], rev["invariance"])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_residual_logit_has_finite_tails_strict_order_and_stable_inverse(dtype):
    link = GEOMETRY_REGISTRY.build("smooth_monotone_unwarp", latent_dim=3).to(dtype)
    with torch.no_grad():
        link.beta.copy_(torch.tensor([-100.0, 0.0, 100.0]))
        link.log_scale.copy_(torch.tensor([-0.1, -0.4, -0.1]))
        link.bias.copy_(torch.tensor([0.1, -0.05, 0.02]))
    u = torch.linspace(1e-6, 1 - 1e-6, 10001, dtype=dtype)[:, None].expand(-1, 3).requires_grad_()
    y = link(u)
    assert (y.diff(dim=0) > 0).all() and y.abs().max() <= 1
    with torch.no_grad():
        torch.testing.assert_close(link.inverse(y), u, atol=4e-6 if dtype == torch.float32 else 1e-12, rtol=0)
    y.sum().backward()
    assert torch.isfinite(u.grad).all() and u.grad.min() > 0


def world(**kwargs):
    return VisualJEPAWorldModel(
        "coord_moments", dict(latent_dim=32, base_channels=8), "sigreg", {}, 2, 3, hidden_dim=32, **kwargs
    )


def test_masked_visible_innovation_train_only_no_target_gradient():
    torch.manual_seed(4)
    wm = world(mask_fraction=0.25)
    before, after = [torch.randn(5, 32, 4, 4, requires_grad=True) for _ in range(2)]
    action = torch.randn(5, 2, requires_grad=True)
    wm.masked_innovations(before, after, action).backward()
    assert after.grad is None and action.grad.norm() > 0
    assert ((before.grad.abs().sum(1) == 0).sum((1, 2)) == 4).all()
    obs = torch.rand(5, 3, 64, 64)
    losses = wm.compute_factual_loss(obs, action, obs.flip(-1))
    losses["total"].backward()
    assert "masked_innovations" in losses and wm.token_predictor[0].weight.grad.norm() > 0
    assert not hasattr(world(), "token_predictor")


def policy_case(kind):
    wm = world(geometry="smooth_monotone_unwarp", mask_fraction=0.25)
    rgb = torch.rand(3, 3, 64, 64)
    a = torch.rand(3, 2)
    if kind == "precision":
        actor = CONTROLLER_REGISTRY.build("subspace_belief_v5", target_dim=32, action_dim=2)

        class Forbidden(nn.Module):
            def forward(self, *args):
                pytest.fail("State probe accessed")

        wm.readout_probe = wm.predictor_rd = wm.var_head_rd = Forbidden()
        with pytest.raises(ValueError):
            CounterfactualPolicy(wm, controller=actor, readout_mode="readout")
        policy = CounterfactualPolicy(wm, controller=actor)
        inputs = (
            rgb,
            a,
            rgb.flip(-1),
            rgb.flip(-2),
            (torch.ones(3, 16), torch.randn(3, 16)),
            torch.tensor([True, False, False]),
        )
    else:
        d = 3 if kind == "full" else 32
        head = TRANSPORT_REGISTRY.build(
            "hmi_moe_v5", target_dim=d, latent_dim=32, action_dim=2, spatial_tokens=16
        )
        policy = CounterfactualPolicy(wm, transport=head, readout_mode="readout" if d == 3 else "feat")
        inputs = (rgb, a, rgb.flip(-1), -a)
    return policy.eval(), inputs


@pytest.mark.parametrize("kind", ["precision", "low_rank", "full"])
def test_v5_export_and_repeatability(kind):
    policy, inputs = policy_case(kind)
    with torch.no_grad():
        expected = policy(*inputs)
        exported = torch.export.export(policy, inputs).module()
        torch.testing.assert_close(exported(*inputs), expected)
        if kind == "precision":
            replanned = torch.export.export(policy, inputs, kwargs={"replan": True}).module()
            torch.testing.assert_close(replanned(*inputs, replan=True), policy(*inputs, replan=True))
    assert min(policy.benchmark(inputs, n_iters=2, n_warmup=1).values()) > 0


def test_gc_restoration_on_timing_exception():
    enabled = gc.isenabled()

    def raises():
        assert not gc.isenabled()
        raise RuntimeError("timed failure")

    with pytest.raises(RuntimeError, match="timed failure"):
        measure_latency_ms(raises, torch.device("cpu"), 0, 1)
    assert gc.isenabled() == enabled


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-only timing")
@pytest.mark.parametrize("kind", ["precision", "full"])
def test_cuda_graph_latency_includes_encoding_and_fusion(kind):
    policy, inputs = policy_case(kind)
    metrics = policy.cuda().benchmark(
        torch.utils._pytree.tree_map(lambda x: x.cuda(), inputs), cuda_graph=True, n_iters=60
    )
    assert all(0 < v < 100 for v in metrics.values())
    if "4090" in torch.cuda.get_device_name():
        assert metrics["b1_latency_ms"] < 1 and metrics["b1_p95_ms"] < 2


def test_opposite_actions_recover_commands_using_only_fork_action_losses():
    """Synthetic linear observation model with a hidden, persistent scalar gain."""
    torch.manual_seed(99)
    actor = belief()
    with torch.no_grad():
        actor.factual_actor.ctrl.weight.copy_(torch.eye(16))
        for p in actor.factual_actor.head.parameters():
            p.zero_()
    actor.factual_actor.requires_grad_(False)
    opt = torch.optim.AdamW(actor.parameters(), lr=0.002)
    n = 192
    z = torch.zeros(n, 16)

    def data(a, gain):
        move = torch.nn.functional.pad(a, (0, 14))
        observed = (1 + gain) * move
        return observed, observed - move, torch.ones_like(z) * 0.2

    for i in range(260):
        gain = torch.rand(n, 1) * 0.9 - 0.45
        a, b = torch.rand(2, n, 2) * 2 - 1
        ya, ra, sa = data(a, gain)
        yb, rb, sb = data(b, gain)
        opt.zero_grad()
        loss = actor.compute_fork_loss(z, a, b, ya, yb, ra, rb, sa, sb)
        loss["total"].backward()
        opt.step()

    with torch.no_grad():
        a = torch.rand(n, 2) * 2 - 1
        gain = torch.linspace(-0.4, 0.4, n)[:, None]
        goal = torch.rand(n, 2) - 0.5
        b = goal / (1 + gain)
        yg, *_ = data(b, gain)
        ya, ra, sa = data(a, gain)
        _, old = actor.step(z, yg, a, ya, ra, sa)
        now, _ = actor.step(z, yg, -a, -ya, -ra, sa, old)
        # A raw EMA with equal weights sees zero for every gain. Give its
        # action decoder the exact marginal mean inverse gain (least-squares
        # optimum for this independent goal distribution).
        raw_ema = (ra - ra) * 0.5
        assert raw_ema.count_nonzero() == 0
        baseline = goal * (1 / (1 + gain)).mean()
        assert (now - b).square().mean() < 0.2 * (baseline - b).square().mean()
