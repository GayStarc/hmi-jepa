"""Offline-oracle boundaries, statistical units, and end-to-end V5 smoke tests."""

from pathlib import Path
from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn
import yaml

from hmi_jepa import SAMPLER_REGISTRY
from hmi_jepa.envs import DriftBoatEnv
from hmi_jepa.eval import ResultStore
from hmi_jepa.models import VisualJEPAWorldModel
from hmi_jepa.pipelines.benchmark_data import Pairs, collect_logs, collect_queries
from hmi_jepa.pipelines.benchmark_training import (
    build_actor,
    encode_queries,
    sequential_order,
    train_precision,
)
from hmi_jepa.pipelines.benchmark_v5 import run
from hmi_jepa.pipelines.report_v5 import aggregate, paired, verify
from hmi_jepa.pipelines import v5_data


@pytest.fixture(autouse=True, scope="module")
def small_models():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(threads)


def config():
    cfg = yaml.safe_load(Path("configs/benchmark_v5.yaml").read_text())
    cfg["train"].update(head_steps=2, actor_steps=3, calibration_steps=3, wm_epochs=1, batch=16)
    cfg["eval"].update(budgets=[4, 8], warm_start=2, plans=4, latency_iters=1)
    return cfg


def world():
    return VisualJEPAWorldModel(
        "coord_moments", dict(latent_dim=32, base_channels=8), "sigreg", {}, 2, 2, hidden_dim=32
    )


def test_d_optimal_stages_match_direct_logdet_and_reject_cluster_outliers():
    sampler = SAMPLER_REGISTRY.build("d_optimal_active")
    design = torch.eye(4, dtype=torch.float64)[[0] * 12 + [1, 2, 3]]
    score = torch.ones(len(design), dtype=torch.float64)
    score[1] = 1e20
    seen = []

    def scorer(ids):
        seen.append(ids.tolist())
        return score

    ids = sampler.acquire(design, torch.tensor([0]), [2, 3, 4], scorer)
    assert seen == [[0], [0, 12], [0, 12, 13]]
    assert torch.equal(ids, torch.tensor([0, 12, 13, 14]))
    torch.testing.assert_close(sampler.weights(score), torch.ones_like(score))
    info = torch.eye(4, dtype=torch.float64) * sampler.ridge
    for pos, i in enumerate(ids):
        if pos:
            trials = info + design[:, :, None] * design[:, None, :]
            gain = (torch.logdet(trials) - torch.logdet(info)) * sampler.weights(score)
            gain[ids[:pos]] = -torch.inf
            assert i == gain.argmax()
        info += torch.outer(design[i], design[i])
    with pytest.raises(ValueError):
        sampler.acquire(design, torch.tensor([0, 0]), [4], scorer)


def test_d_optimal_refits_cannot_access_unpurchased_outcomes():
    cfg = config()
    wm = world()
    torch.manual_seed(12)
    z = torch.randn(30, 32)
    a, b, ya, yb, ma, mb, sa, sb = torch.rand(8, 30, 2)
    ca, cb = torch.rand(2, 30, 16)
    data = Pairs(z, a, b, ya, yb, ma, mb, sa, sb, ca, cb, z, torch.ones(30))
    sampler = SAMPLER_REGISTRY.build("d_optimal_active")
    x = sampler.design(z, a, b, ya - ma, sa, sb)
    torch.testing.assert_close(x.norm(dim=1), torch.ones(30))

    class Oracle:
        def __init__(self, allowed):
            self.z, self.a, self.b, self.ya, self.ma, self.sa, self.sb = z, a, b, ya, ma, sa, sb
            self.allowed = allowed
            self.purchases = []

        def __getitem__(self, index):
            assert torch.equal(index, self.allowed[len(self.purchases)])
            self.purchases.append(index)
            return data[index]

    def run_order(pool):
        torch.manual_seed(39)
        return sequential_order(cfg, wm, pool, torch.arange(len(z)))

    order = run_order(data)
    oracle = Oracle([order[:2], order[:4]])
    assert torch.equal(run_order(oracle), order)
    assert len(oracle.purchases) == 2 and order.unique().numel() == 8
    poison = deepcopy(data)
    unseen = torch.ones(30, dtype=torch.bool)
    unseen[order[:4]] = False
    poison.yb[unseen] = torch.nan
    poison.cb[unseen] = torch.nan
    assert torch.equal(run_order(poison), order)


@pytest.mark.parametrize("seed", range(4))
def test_pseudo_contrast_guard_nested_budgets_diversity_and_adaptive_weights(seed):
    g = torch.Generator().manual_seed(seed)
    episode = np.tile(np.arange(100), 5)
    time = np.repeat(np.arange(5), 100)
    z = torch.randn(500, 12, generator=g) * 0.4
    a = torch.rand(500, 2, generator=g) * 2 - 1
    a[:100] = a[100:200]
    sampler = SAMPLER_REGISTRY.build("contrastive_pseudo_fork", window=2, episode_cap=2, min_contrast=0.5)
    last = []
    for budget in (16, 32, 64, 128):
        i, j, w = sampler.sample(z, episode, time, budget, action=a)
        assert (episode[i] == episode[j]).all() and np.bincount(episode[i]).max() <= 2
        assert (np.abs(time[j] - time[i]) <= 2).all() and (time[i] != time[j]).all()
        assert ((a[i] - a[j]).norm(dim=1) >= 0.5).all()
        pairs = list(zip(i.tolist(), j.tolist()))
        assert pairs[: len(last)] == last and len(set(pairs)) == budget
        d2 = (z[i] - z[j]).square().mean(1)
        bw = d2.sqrt().median().clamp(0.05, 1.5)
        torch.testing.assert_close(w, torch.exp(-d2 / (2 * bw**2)))
        last = pairs
    with pytest.raises(ValueError, match="Insufficient"):
        sampler.sample(z, episode, time, 1, action=torch.zeros_like(a))


def test_precision_training_forbids_probes_state_and_discontinuous_histories():
    cfg = config()
    wm = world()

    class Forbidden(nn.Module):
        def forward(self, *args):
            pytest.fail("Readout used during belief training")

    wm.readout_probe = wm.predictor_rd = wm.var_head_rd = Forbidden()
    rng = np.random.default_rng(22)
    env = DriftBoatEnv()
    logs = collect_logs(env, rng, 5, 3, "cpu")
    logs.states[:] = logs.following[:] = np.nan
    pool = collect_queries(env, rng, 12, "cpu")
    pool.states[:] = pool.target[:] = np.nan
    pairs = encode_queries(wm, pool, "feat")
    subspace = build_actor(cfg, wm, "hmi_intact_subspace", "feat")
    trained = train_precision(cfg, wm, subspace, pairs, logs)
    for p, q in zip(trained.factual_actor.parameters(), subspace.factual_actor.parameters()):
        assert torch.equal(p, q) and not p.requires_grad
    assert trained.correction[-1].weight.norm() > 0
    logs.time[1::3] += 4
    with pytest.raises(ValueError, match="consecutive"):
        train_precision(cfg, wm, subspace, pairs, logs)
    logs.time = np.arange(len(logs.time))
    logs.episode = np.arange(len(logs.time))
    with pytest.raises(ValueError, match="consecutive"):
        train_precision(cfg, wm, subspace, pairs, logs)


def test_paired_intervals_include_seed_covariance_and_correct_win_direction():
    result = paired([8, 22, 100], [7, 21, 99])
    assert result["lo"] == result["hi"] == 1 and result["wins"] == 3
    result = paired([0, 2, 4], [1, 2, 3], higher=False)
    assert result["wins"] == 1 and result["delta"] == 0
    assert result["hi"] == pytest.approx(4.3026527299 / np.sqrt(3))


def test_cached_v5_cpu_benchmark_and_ledger_exhaustiveness(tmp_path, monkeypatch):
    # The CUDA and CPU latency tests execute real B1 / B64 policy calls separately.
    # Isolate ledger checks from the cost of timing 102 CPU policies.
    from hmi_jepa.pipelines import benchmark_v4

    monkeypatch.setattr(
        benchmark_v4,
        "benchmark_latency",
        lambda *args: {f"b{b}_{k}_ms": 1.0 for b in (1, 64) for k in ("latency", "p95")},
    )
    cfg = config()
    cfg.update(device="cpu", output_dir=str(tmp_path), cache_workers=1)
    cfg["regimes"] = {k: cfg["regimes"][k] for k in ("drift_boat", "gain_reach")}
    cfg["data"].update(factual=40, episodes=12, forks=20, test=24)
    (tmp_path / "cache").mkdir()
    for name in cfg["regimes"]:
        for seed in cfg["seeds"]:
            v5_data.collect(cfg, name, seed)
    run(cfg)
    ledger = ResultStore(tmp_path / "metrics.jsonl").load_all()
    raw = [r for r in ledger if r.seed != -1]
    assert len(raw) == 6 * (9 + 8 + 2 * 5)
    with pytest.raises(ValueError):
        verify(raw[:-1], cfg)
    with pytest.raises(ValueError):
        verify(raw + raw[:1], cfg)
    summaries = list(aggregate(raw, cfg))
    assert summaries == ledger[len(raw) :]
    row = next(r for r in summaries if r.regime == "macro" and r.meta["label"] == "subspace_belief_v5")
    by_seed = [
        np.mean(
            [
                r.metrics["success_pct"]
                for r in raw
                if r.meta["label"] == "subspace_belief_v5" and r.seed == seed
            ]
        )
        for seed in cfg["seeds"]
    ]
    assert row.metrics["success_pct_std"] == pytest.approx(np.std(by_seed, ddof=1))
    for filename in ("summary.md", "tables.tex"):
        assert f"{row.metrics['success_pct_mean']:.3f}" in (tmp_path / filename).read_text()
