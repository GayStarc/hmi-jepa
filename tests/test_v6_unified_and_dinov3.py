"""V6 integration, invariants, causal input boundaries and GPU timing."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from hypothesis import given, settings, strategies as st

from hmi_jepa import CONTROLLER_REGISTRY, ENCODER_REGISTRY
from hmi_jepa.models import (
    CounterfactualPolicy,
    FrozenDINOv3,
    SpatialResidualGate,
    UnifiedHMI,
    VisualJEPAWorldModel,
)
from hmi_jepa.models.dinov3_adapter import DEFAULT_CHECKPOINT, spatial_maps
from hmi_jepa.pipelines.benchmark_data import Transitions
from hmi_jepa.pipelines.v6_training import cache_features, fingerprint, persistent_windows


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def trained_anchor():
    anchor = CONTROLLER_REGISTRY.build("hmi_intact_subspace", target_dim=32, action_dim=2)
    v5 = CONTROLLER_REGISTRY.build("subspace_belief_v5", target_dim=32, action_dim=2)
    with torch.no_grad():
        anchor.delta_mu_head.weight.normal_(0, 0.05)
        v5.correction[-1].weight.normal_()
    return anchor, v5


def inputs(n=9):
    start, goal, obs, r, sd = torch.randn(5, n, 32)
    return start, goal, torch.rand(n, 2), obs, r, sd.abs()


def test_first_action_uses_the_entire_fitted_anchor_even_after_refinement():
    anchor, v5 = trained_anchor()
    model = CONTROLLER_REGISTRY.build("unified_hmi_v6", target_dim=32, action_dim=2).initialize(anchor, v5)
    args = inputs()
    expected = anchor(*args)
    assert not torch.equal(expected, anchor.factual_actor(*args[:2]))
    a, state = model(*args)
    assert torch.equal(a, expected) and torch.equal(model(*args, state)[0], expected)
    with torch.no_grad():
        model.correction[-1].bias.fill_(0.6)
    assert torch.equal(model(*args)[0], expected)
    assert not torch.equal(model(*args, state)[0], expected)
    assert not any(p.requires_grad for p in model.anchor.parameters())


@settings(deadline=None, max_examples=18)
@given(st.floats(0.001, 100), st.floats(0.001, 10))
def test_spatial_discount_and_confidence_follow_precision_algebra(distance, precision):
    model = UnifiedHMI(32, 2).double()
    u = torch.ones(4, 16, dtype=torch.double)
    e, p = 2 * u, precision * u
    (prior, weighted, last), gamma = model.update(u, e, p)
    assert not gamma.count_nonzero()
    shifted = u + distance
    rho = model.retention(shifted, last)
    assert (rho > 0).all() and (rho < 1).all() and (rho < model.retention(u, u)).all()
    (total, w, _), gate = model.update(shifted, -e, p, (prior, weighted, last))
    torch.testing.assert_close(total, (1 + rho) * p)
    torch.testing.assert_close(w, (rho - 1) * p * e)
    more = model.update(shifted, -e, p, (2 * prior, 2 * weighted, last))[1]
    assert (0 < gate).all() and (gate < more).all() and (more <= 1).all()
    (w.mean() + gate.mean()).backward()
    # A safety floor bounds the saturated tail. The interior must train.
    if (rho > 1e-6).all():
        assert model.forgetting.weight.grad.norm() > 0
    else:
        assert model.forgetting.weight.grad.norm() == 0


def test_reset_rows_ignore_contaminated_prior_and_do_not_mutate_neighbors():
    model = UnifiedHMI(32, 2)
    with torch.no_grad():
        model.correction[-1].weight.normal_()
    args = inputs()
    reset = torch.arange(9) % 2 == 0
    previous = model(*inputs())[1]
    expected = model(*args, previous)
    fresh = model(*args)
    poisoned = tuple(x.masked_fill(reset[:, None], torch.nan) for x in previous)
    command, updated = model(*args, poisoned, reset)
    for result, empty, continued in zip(
        (command, *updated), (fresh[0], *fresh[1]), (expected[0], *expected[1])
    ):
        assert torch.equal(result[reset], empty[reset])
        assert torch.equal(result[~reset], continued[~reset])
    assert all(x[reset].isnan().all() for x in poisoned)


def test_multistep_gain_refinement_learns_despite_cancelling_raw_innovations():
    torch.manual_seed(16)
    model = UnifiedHMI(16, 2)
    with torch.no_grad():
        for actor in (model.anchor.factual_actor, model.factual_actor):
            actor.ctrl.weight.copy_(torch.eye(16))
            for p in actor.head.parameters():
                p.zero_()
    z = torch.zeros(96, 16)
    sigma = torch.full_like(z, 0.2)

    def batch(gain):
        a = torch.rand(96, 2) * 2 - 1
        goal = torch.rand(96, 2) - 0.5
        target = goal / (1 + gain)
        visual = F.pad(goal, (0, 14))
        obs = F.pad((1 + gain) * a, (0, 14))
        r = F.pad(gain * a, (0, 14))
        first, state = model(z, visual, a, obs, r, sigma)
        second, _ = model(z, visual, -a, -obs, -r, sigma, state)
        return first, second, target

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.003)
    for _ in range(180):
        first, second, target = batch(torch.rand(96, 1) * 0.8 - 0.4)
        opt.zero_grad()
        F.mse_loss(second, target).backward()
        opt.step()
    first, second, target = batch(torch.linspace(-0.4, 0.4, 96)[:, None])
    assert first.count_nonzero() == 0
    assert F.mse_loss(second, target) < 0.15 * F.mse_loss(first, target)


def make_policy():
    wm = VisualJEPAWorldModel(
        "coord_moments",
        dict(latent_dim=48, base_channels=16),
        "sigreg_idm",
        {},
        3,
        6,
        hidden_dim=128,
        residual_readout=True,
    )
    model = UnifiedHMI(48, 3)
    with torch.no_grad():
        model.correction[-1].weight.normal_(0, 0.02)
    policy = CounterfactualPolicy(wm, controller=model)
    rgb = torch.rand(4, 3, 64, 64)
    inp = (rgb, torch.rand(4, 3), rgb.flip(-1), rgb.flip(-2))
    return policy.eval(), inp


@pytest.mark.parametrize("replan", [False, True])
def test_unified_policy_export_and_no_privileged_input(replan):
    policy, inp = make_policy()
    with pytest.raises(ValueError, match="feature-only"):
        CounterfactualPolicy(policy.world, controller=policy.controller, readout_mode="readout")

    class Forbidden(nn.Module):
        def forward(self, *args):
            pytest.fail("Forbidden state readout")

    policy.world.readout_probe = policy.world.predictor_rd = policy.world.var_head_rd = Forbidden()
    with torch.no_grad():
        if replan:
            inp = (*inp, policy(*inp)[1], torch.tensor([True, False, True, False]))
        expected = policy(*inp, replan=replan)
        exported = torch.export.export(policy, inp, kwargs={"replan": replan}).module()
        torch.testing.assert_close(exported(*inp, replan=replan), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_unified_cuda_graph_latency_including_populated_history():
    policy, inp = make_policy()
    policy.cuda()
    inp = tuple(x.cuda() for x in inp)
    with torch.no_grad():
        state = policy(*inp)[1]
    metrics = policy.benchmark(
        (*inp, state, torch.zeros(4, dtype=torch.bool, device="cuda")),
        cuda_graph=True,
        replan=True,
        batches=(1,),
        n_iters=100,
    )
    assert 0 < metrics["b1_latency_ms"] and 0 < metrics["b1_p95_ms"]
    if "4090" in torch.cuda.get_device_name():
        assert metrics["b1_latency_ms"] < 1 and metrics["b1_p95_ms"] < 1.5


class GridBackbone(nn.Module):
    """Prefix sentinels and spatial block averages make row/column swaps detectable."""

    def __init__(self, registers=4):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=3, num_register_tokens=registers, patch_size=16)
        self.weight = nn.Parameter(torch.ones(3))
        self.calls = 0

    def forward(self, pixel_values, return_dict=False):
        self.calls += 1
        patches = F.avg_pool2d(pixel_values, 16, 16).flatten(2).transpose(1, 2) * self.weight
        prefix = patches.new_full((len(patches), 1 + self.config.num_register_tokens, 3), 999.0)
        prefix[:, 0] = patches.mean(1)
        return (torch.cat((prefix, patches), 1),)


@pytest.mark.parametrize("size,registers", [(128, 0), (160, 4), (224, 8)])
def test_register_stripping_imagenet_normalization_and_row_major_alignment(size, registers):
    dino = ENCODER_REGISTRY.build(
        "dinov3_vits16_frozen", backbone=GridBackbone(registers), image_size=size, latent_dim=8
    )
    dino.train()
    assert not dino.backbone.training and not any(p.requires_grad for p in dino.parameters())
    n = size // 16
    ramp = torch.linspace(0, 1, n * n).reshape(1, 1, n, n).expand(2, 3, n, n)
    obs = ramp.repeat_interleave(16, 2).repeat_interleave(16, 3)
    cls, patches = dino.extract(obs)
    expected = (ramp - dino.mean) / dino.std
    torch.testing.assert_close(patches, expected.flatten(2).transpose(1, 2), atol=1e-5, rtol=1e-5)
    assert patches.shape == (2, n * n, 3) and cls.abs().max() < 5
    assert dino.xy[0].tolist() == [-1.0, -1.0] and dino.xy[n - 1].tolist() == [1.0, -1.0]
    with pytest.raises(ValueError):
        dino.split_tokens(patches)


def test_factual_only_projection_cache_and_temporal_boundaries():
    torch.manual_seed(51)

    def cohort():
        parent = torch.rand(16, 3, 64, 64)
        return Transitions(
            parent,
            torch.rand(16, 2),
            parent.flip(-1),
            None,
            None,
            np.repeat(np.arange(4), 4),
            np.tile(np.arange(4), 4),
        )

    wm = VisualJEPAWorldModel(
        "dinov3_vits16_frozen", dict(backbone=GridBackbone(), image_size=64, latent_dim=8), "sigreg", {}, 2, 2
    )
    alternate = deepcopy(wm)
    train, test = cohort(), cohort()
    initial = fingerprint(wm.encoder.backbone)
    bank = cache_features(wm, [train, test], 8)
    test.parent.fill_(0)
    cache_features(alternate, [train, test], 8)
    torch.testing.assert_close(wm.encoder.projection, alternate.encoder.projection, rtol=0, atol=0)
    assert fingerprint(wm.encoder.backbone) == initial
    calls = wm.encoder.backbone.calls
    assert persistent_windows(wm, bank[0], 4)[0].shape == (4, 4, 8)
    assert wm.encoder.backbone.calls == calls == 8
    bank[0].time[::4] += 1
    with pytest.raises(ValueError, match="persistent"):
        persistent_windows(wm, bank[0], 4)
    wm.encoder.backbone.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        cache_features(wm, [train], 8)


def test_heatmaps_are_exact_pooled_gate_inputs_without_alternate_outcome():
    gate = SpatialResidualGate(8, 3, 6, 100)
    z, a = torch.randn(4, 8), torch.rand(4, 3)
    changes = 3 * torch.rand(4, 100)
    changes[:, 0] = 0
    observed, ratio, kept = spatial_maps(gate, z, a, changes, 10)
    assert ratio.shape == (4, 10, 10) and ratio.min() >= 0 and ratio.max() <= 1
    torch.testing.assert_close(observed * ratio, kept)
    weights = gate.attention.T
    pooled = (kept.flatten(1) @ weights + 1e-6) / (changes @ weights + 1e-6)
    torch.testing.assert_close(gate(z, a, changes), pooled)
    with pytest.raises(ValueError):
        spatial_maps(gate, z, a, changes, 8)


@pytest.mark.skipif(not (DEFAULT_CHECKPOINT / "model.safetensors").is_file(), reason="Optional local model")
def test_local_official_checkpoint_matches_huggingface_sequence():
    model = FrozenDINOv3().eval()
    x = torch.rand(2, 3, 160, 160)
    with torch.no_grad():
        seq = model.backbone(pixel_values=(x - model.mean) / model.std, return_dict=False)[0]
        cls, patch = model.extract(x)
    assert seq.shape == (2, 105, 384)
    assert torch.equal(seq[:, 0], cls) and torch.equal(seq[:, 5:], patch)
    assert not any(p.requires_grad for p in model.parameters())


def test_history_training_cannot_consume_readouts_or_episode_targets():
    from hmi_jepa.envs import DriftBoatEnv
    from hmi_jepa.pipelines.benchmark_data import collect_logs, collect_queries
    from hmi_jepa.pipelines.benchmark_training import encode_queries
    from hmi_jepa.pipelines.v6_training import train_unified

    class Forbidden(nn.Module):
        def forward(self, *args):
            pytest.fail("Readout reached label-free training")

    torch.manual_seed(2)
    wm = VisualJEPAWorldModel("coord_moments", dict(latent_dim=32, base_channels=8), "sigreg", {}, 2, 2)
    wm.readout_probe = wm.predictor_rd = wm.var_head_rd = Forbidden()
    rng = np.random.default_rng(2)
    env = DriftBoatEnv()
    logs = collect_logs(env, rng, 8, 5, "cpu")
    logs.states[:] = logs.following[:] = np.nan
    events = collect_queries(env, rng, 12, "cpu")
    events.target[:] = events.states[:] = np.nan
    cfg = {
        "data": {"persistence": 5},
        "controllers": {"unified_hmi_v6": {"mode": "feat"}},
        "train": {"refine_steps": 3, "lr": 0.002},
    }
    anchor, teacher = trained_anchor()
    teacher.factual_actor.load_state_dict(anchor.factual_actor.state_dict())
    model = train_unified(cfg, wm, anchor, teacher, encode_queries(wm, events, "feat"), logs)
    assert model.correction[-1].weight.norm() > 0
    assert model.forgetting.weight.grad.norm() > 0
    assert torch.isfinite(model.forgetting.weight).all()
    assert all(torch.equal(p, q) for p, q in zip(model.anchor.parameters(), anchor.parameters()))


def test_disabled_and_mixed_precision_choice_is_explicit():
    adapter = FrozenDINOv3(backbone=GridBackbone(), image_size=64, latent_dim=8, autocast=True)
    resized = adapter.extract(torch.rand(2, 3, 160, 160))
    assert resized[1].shape == (2, 16, 3)
    with pytest.raises(ValueError, match="whole patch"):
        FrozenDINOv3(backbone=GridBackbone(), image_size=130, latent_dim=8)


def test_v6_rejects_provenance_directories_before_collecting():
    from hmi_jepa.pipelines.v6_data import prepare

    for version in (4, 5):
        with pytest.raises(ValueError, match="distinct V6"):
            prepare({"output_dir": f"runs/v{version}_benchmark"})


@pytest.mark.skipif(not (DEFAULT_CHECKPOINT / "model.safetensors").is_file(), reason="Optional local model")
def test_official_dino_unified_policy_export_with_history():
    wm = VisualJEPAWorldModel("dinov3_vits16_frozen", dict(image_size=160, latent_dim=48), "sigreg", {}, 3, 6)
    policy = CounterfactualPolicy(wm, controller=UnifiedHMI(48, 3)).eval()
    rgb = torch.rand(1, 3, 160, 160)
    inputs = (rgb, torch.rand(1, 3), rgb.flip(-1), rgb.flip(-2))
    with torch.no_grad():
        inputs = (*inputs, policy(*inputs)[1], torch.zeros(1, dtype=torch.bool))
        expected = policy(*inputs, replan=True)
        exported = torch.export.export(policy, inputs, kwargs={"replan": True}).module()
        torch.testing.assert_close(exported(*inputs, replan=True), expected)


def test_matched_resolution_check_rejects_drift_in_non_test_splits(monkeypatch, tmp_path):
    from hmi_jepa.pipelines import benchmark_v6 as bench

    paths = [tmp_path / f"{resolution}.npz" for resolution in (64, 160)]
    monkeypatch.setattr(bench.v6_data, "compact_source", lambda *args: paths[0])
    monkeypatch.setattr(bench.v6_data, "foundation_config", lambda cfg: paths[1])
    monkeypatch.setattr(bench.v5_data, "cache_path", lambda path, *args: path)
    data = {"0_action": [1], "1_episode": [2], "2_disturbances": [3], "3_target": [4]}
    for size, path in zip((64, 160), paths):
        np.savez(path, **data, **{"0_parent": np.zeros((3, size, size))})
    bench.verify_matched({}, "cube_contact", 0)
    for key in data:
        np.savez(paths[1], **{**data, key: [0], "0_parent": np.zeros((3, 160, 160))})
        with pytest.raises(AssertionError, match=key):
            bench.verify_matched({}, "cube_contact", 0)
