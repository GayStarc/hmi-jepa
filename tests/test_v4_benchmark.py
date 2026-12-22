"""Regression checks for ledger integrity, exact replay, budgets and split isolation."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from hmi_jepa import ENV_REGISTRY
from hmi_jepa.eval import ResultStore
from hmi_jepa.pipelines.benchmark_v4 import run
from hmi_jepa.pipelines.report_v4 import verify
from hmi_jepa.pipelines.train_pipeline import split_fork_indices


def test_diagnostics_import_is_lazy():
    subprocess.run(
        [
            sys.executable,
            "-Werror",
            "-c",
            "import sys, hmi_jepa.eval; assert 'hmi_jepa.eval.physics_diagnostics' not in sys.modules",
        ],
        check=True,
    )


def test_legacy_rejects_unusable_fork_splits():
    for ids, p in [([1], 0.15), ([1, 1], 0.15), ([1, 2], 0), ([1, 2], 1)]:
        with pytest.raises(ValueError):
            split_fork_indices(np.array(ids), p)


@pytest.mark.parametrize("regime", ["cube_contact", "cube_gain"])
def test_real_cube_snapshot_full_integration_and_hd(regime):
    if not all(importlib.util.find_spec(package) for package in ("ogbench", "mujoco")):
        pytest.skip("Optional OGBench dependencies unavailable")
    env = ENV_REGISTRY.build("ogbench_cube_3d", regime=regime, require_mujoco=True)
    try:
        rng = np.random.default_rng(17)
        assert env.backend == "mujoco" and env.verify_exact_restoration(3, 3) == 0
        state = env.reset(rng)
        snap = env.get_snapshot()
        assert env.render(size=256, goal_state=state).shape == (256, 256, 3)
        act, eps = env.sample_action(rng), env.sample_disturbance(rng)
        first = env.step_with_disturbance(act, eps)
        after = env.get_snapshot()
        env.restore_snapshot(snap)
        second = env.step_with_disturbance(act, eps)
        np.testing.assert_array_equal(first.obs, second.obs)
        np.testing.assert_array_equal(after.meta["integration"], env.get_snapshot().meta["integration"])
        assert first.info["contact"] == second.info["contact"]
    finally:
        env.close()


def test_small_benchmark_reports_every_arm_and_replaces_old_ledger(tmp_path):
    cfg = yaml.safe_load(Path("configs/benchmark_v4.yaml").read_text())
    cfg.update(device="cpu", output_dir=str(tmp_path))
    cfg["regimes"] = {k: cfg["regimes"][k] for k in ("drift_boat", "cube_gain")}
    cfg["regimes"]["cube_gain"]["kwargs"]["prefer_mujoco"] = False
    cfg["data"].update(factual=40, forks=20, test=24, episodes=10)
    cfg["train"].update(wm_epochs=1, calibration_steps=3, head_steps=2, actor_steps=3, batch=16)
    cfg["eval"].update(plans=3, budgets=[4, 8], warm_start=2, latency_iters=1, horizon=2)
    store = ResultStore(tmp_path / "metrics.jsonl")
    store.path.write_text("old run\n")
    run(cfg)
    rows = store.load_all()
    assert len(rows) == 2 * (7 + 6 + 6)
    assert all(np.isfinite(list(row.metrics.values())).all() for row in rows)
    for row in rows:
        if row.meta["group"] == "scaling":
            pseudo = row.meta["label"] == "pseudo_fork"
            assert row.meta["resets"] == (0 if pseudo else row.meta["budget"])
        if row.meta["label"] == "hmi_intact_subspace":
            assert row.readout_mode == "feat"
        if row.meta["label"] == "hmi_0_denoised":
            assert row.meta["budget"] == 0
    with pytest.raises(ValueError):
        verify(rows + rows[:1])
    with pytest.raises(ValueError):
        verify([r for r in rows if r.meta["label"] != "ensemble"])
    for ext in ("md", "tex"):
        text = (tmp_path / f"summary.{ext}").read_text()
        assert f"{rows[0].metrics['cf_r2']:.3f}" in text
        assert "M4 Subspace" in text and "M3 Zero-reset" in text


def test_feature_controller_training_does_not_use_readouts(monkeypatch):
    from hmi_jepa.pipelines.benchmark_data import collect_logs, collect_queries
    from hmi_jepa.pipelines.benchmark_training import (
        calibrate_world,
        encode_queries,
        train_actor,
        train_world,
    )

    cfg = yaml.safe_load(Path("configs/benchmark_v4.yaml").read_text())
    cfg["train"].update(wm_epochs=1, calibration_steps=1, actor_steps=2, head_steps=2, batch=8)
    env = ENV_REGISTRY.build("drift_boat")
    rng = np.random.default_rng(123)
    logs = collect_logs(env, rng, 16, 1, "cpu")
    queries = collect_queries(env, rng, 8, "cpu")
    wm, cache, _ = calibrate_world(cfg, train_world(cfg, env, logs), logs)

    def forbidden(*args):
        pytest.fail("Feature training touched readout labels")

    monkeypatch.setattr(wm, "probe_readout", forbidden)
    monkeypatch.setattr(wm, "predict_readout_from_latent", forbidden)
    queries.states.fill(np.nan)
    queries.target.fill(np.nan)
    pairs = encode_queries(wm, queries, "feat")
    actor = train_actor(cfg, wm, "hmi_intact_subspace", "feat", cache, pairs)
    assert all(p.isfinite().all() for p in actor.parameters())
