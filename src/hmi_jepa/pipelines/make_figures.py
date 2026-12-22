"""Generate summary figures strictly from Single-Source-of-Truth ResultStore (zero hardcoded numbers)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..eval.result_store import ResultStore


def plot_summary(metrics_path: str | Path, out_path: str | Path) -> Path:
    store = ResultStore(metrics_path)
    records = store.load_all()
    if not records:
        raise ValueError(f"No records found in {metrics_path}")

    labels = [f"{r.env_name}\n({r.transport})" for r in records]
    cwm_vals = [r.metrics.get("cf_r2_cwm", 0.0) for r in records]
    hmi_vals = [r.metrics.get("cf_r2_hmi", 0.0) for r in records]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(labels)), 4.2))
    ax.bar(x - width / 2, cwm_vals, width, label="Rigid CWM (K=I)", color="#d97724")
    ax.bar(x + width / 2, hmi_vals, width, label="HMI-JEPA", color="#1f77b4")
    ax.set_ylabel("Physical CF R² (%)")
    ax.set_title("Counterfactual R² from ResultStore (Single Source of Truth)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    p = plot_summary(args.metrics, args.out)
    print(f"Saved figure to {p}")


if __name__ == "__main__":
    main()
