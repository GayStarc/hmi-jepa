"""End-to-end smoke tests across 2D ContactPush and 3D OGBenchCube pipelines."""

from __future__ import annotations

from pathlib import Path

from hmi_jepa.eval.result_store import ResultStore
from hmi_jepa.pipelines.make_figures import plot_summary
from hmi_jepa.pipelines.train_pipeline import run_experiment


def test_end_to_end_2d_and_3d_smoke(tmp_path: Path) -> None:
    metrics_dir = tmp_path / "runs"
    for env_name, env_kwargs in [
        ("contact_push", {"image_size": 64, "disturbance_mode": "actuator_offset"}),
        ("ogbench_cube_3d", {"image_size": 64, "regime": "cube_contact", "prefer_mujoco": False}),
    ]:
        cfg = {
            "seed": 0,
            "device": "cpu",
            "env": {"name": env_name, "kwargs": env_kwargs},
            "encoder": {"name": "coord_cnn", "kwargs": {"latent_dim": 32, "base_channels": 16}},
            "regularizer": {"name": "sigreg_idm", "kwargs": {"sigreg_weight": 0.1, "lookback_weight": 0.1, "idm_weight": 0.5}},
            "transport": {"name": "hmi_sparse", "kwargs": {"hidden_dim": 32, "low_rank": 4}},
            "controller": {"name": "hmi_intact_direct", "kwargs": {"hidden_dim": 32}},
            "train": {"batch_size": 32, "lr": 1e-3},
            "eval": {"output_dir": str(metrics_dir)},
        }
        rec = run_experiment(cfg, fast_smoke=True)
        assert rec.metrics["b1_latency_ms"] > 0.0

    store = ResultStore(metrics_dir / "metrics.jsonl")
    assert len(store.load_all()) == 2
    fig_path = plot_summary(metrics_dir / "metrics.jsonl", tmp_path / "summary.png")
    assert fig_path.exists() and fig_path.stat().st_size > 0
