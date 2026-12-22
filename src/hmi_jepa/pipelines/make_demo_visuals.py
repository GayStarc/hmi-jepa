"""Build slides from one verified ledger and live replay of its trained policies."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from .. import ENV_REGISTRY
from ..envs.renderer import apply_dynamic_distractor
from ..eval import ResultStore
from ..models import CounterfactualPolicy, VisualJEPAWorldModel
from .benchmark_training import build_actor
from .report_v4 import NAMES, verify
from .rollouts import load_demo_inputs, rollout

INK, MUTED, GRID = "#102d43", "#476174", "#dce5eb"
BLUE, TEAL, AMBER, PURPLE = "#436ca8", "#007c70", "#c65a29", "#7452a2"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }
)


def canvas(kicker, title, subtitle):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(
        0.045,
        0.945,
        "HMI-JEPA    /    CF-LEAPBENCH     +     " + kicker,
        fontsize=11,
        fontweight="bold",
        color=TEAL,
    )
    fig.text(0.045, 0.875, title, fontsize=27, fontweight="bold")
    fig.text(0.045, 0.83, subtitle, fontsize=13, color=MUTED)
    return fig


def save(fig, folder, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{suffix}", dpi=190)
    plt.close(fig)


def metric(rows, name, field, regime=None, budget=None):
    matches = [
        r
        for r in rows
        if r.meta["label"] == name
        and (regime is None or r.regime == regime)
        and (budget is None or r.meta["budget"] == budget)
    ]
    expected = 1 if regime is not None else len({r.regime for r in rows})
    if len(matches) != expected:
        raise ValueError(f"Expected {expected} records for {name}, found {len(matches)}")
    return float(np.mean([r.metrics[field] for r in matches]))


def quantitative(rows, folder):
    regimes = list(dict.fromkeys(r.regime for r in rows))
    ref = rows[0]
    fig = canvas(
        "01    /    PERFORMANCE",
        "Counterfactual prediction and image-goal control",
        f"{ref.meta['test_parents']} test parents per regime   ·   64 × 64 RGB   ·   {ref.meta['gpu']}   ·   seed {ref.seed}",
    )
    methods = [
        "rigid_cwm",
        "hmi_0",
        "hmi_sparse",
        "hmi_0_denoised",
        "hmi_moe",
        "geometry_bounded",
        "geometry_moe",
    ]
    names = ["Rigid CWM", "HMI-0", "HMI-Sparse", "Denoised", "Mixture", "Bounded", "Unwarped"]
    grid = np.array([[metric(rows, m, "cf_r2", r) for r in regimes] for m in methods])
    fig.text(0.045, 0.745, "Physical displacement   /   CF R² (%) ↑", fontsize=15, weight="bold")
    ax = fig.add_axes([0.145, 0.285, 0.39, 0.358])
    cmap = LinearSegmentedColormap.from_list("cf", ["#e59376", "#fbf6f1", "#e8f5f3", "#007568"])
    norm = TwoSlopeNorm(vmin=min(-1, grid.min()), vcenter=0, vmax=max(1, grid.max()))
    ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(
        np.arange(len(regimes)),
        [NAMES[r].replace("Cube-", "Cube\n").replace("ContactPush", "Contact\nPush") for r in regimes],
        fontsize=10,
    )
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(names)), names, fontsize=12)
    ax.tick_params(length=0, pad=10)
    for (i, j), x in np.ndenumerate(grid):
        ax.text(
            j,
            i,
            f"{x:.1f}",
            ha="center",
            va="center",
            color="white" if norm(x) > 0.82 else INK,
            weight="bold" if x == grid[:, j].max() else "normal",
            fontsize=12,
        )
    for y in [2.5, 4.5]:
        ax.axhline(y, lw=3, color="white")
    fig.text(0.045, 0.217, "V3     Rigid CWM, HMI-0 and HMI-Sparse", fontsize=11, color=BLUE, weight="bold")
    fig.text(
        0.045,
        0.17,
        "V4     Denoising, mixture transport and the A-JEPA geometry pair",
        fontsize=11,
        color=TEAL,
        weight="bold",
    )
    fig.text(
        0.045,
        0.114,
        "A negative score indicates more error than predicting the test mean.",
        fontsize=10.5,
        color=MUTED,
    )

    ax = fig.add_axes([0.68, 0.55, 0.255, 0.19])
    fig.text(0.594, 0.745, "Cube-Contact   /   Hit → No RMSE (mm) ↓", fontsize=15, weight="bold")
    values = [metric(rows, m, "hit_to_no_rmse_mm", "cube_contact") for m in methods[:5]]
    ax.barh(np.arange(5), values, color=[BLUE] * 3 + [TEAL] * 2, height=0.57)
    ax.set_yticks(np.arange(5), names[:5], fontsize=11)
    ax.set_xticks([])
    ax.tick_params(length=0, pad=7)
    ax.invert_yaxis()
    for i, x in enumerate(values):
        ax.text(x + 0.02 * max(values), i, f"{x:.1f}", va="center", fontsize=11, weight="bold")

    fig.text(0.594, 0.477, "Control   /   Success vs. latency", fontsize=15, weight="bold")
    ax = fig.add_axes([0.623, 0.16, 0.19, 0.27])
    labels = [
        "intact_direct",
        "cwm_intact_direct",
        "hmi_intact_direct",
        "hmi_intact_direct_feat",
        "hmi_intact_subspace",
        "belief_hmi_intact_direct",
    ]
    points = [(metric(rows, m, "b1_latency_ms"), metric(rows, m, "success_pct")) for m in labels]
    frontier = []
    for x, y in sorted(points):
        if not frontier or y > frontier[-1][1]:
            frontier.append((x, y))
    ax.plot(*zip(*frontier), color=MUTED, ls="--", lw=1.2, zorder=1)
    for (x, y), key, c, s in zip(
        points,
        ["INTACT", "CWM", "HMI Rd.", "HMI Feat.", "Subspace", "Belief"],
        [MUTED, BLUE, "#6398c7", PURPLE, TEAL, AMBER],
        "osD^PX",
    ):
        ax.scatter(x, y, label=key, c=c, s=136, marker=s, edgecolor="white", linewidth=1, zorder=2)
    ax.margins(0.16)
    ax.grid(color=GRID)
    ax.set_xlabel("B1 latency (ms) ↓", fontsize=11)
    ax.set_ylabel("Macro SR (%) ↑", fontsize=11)
    ax.legend(loc="center left", bbox_to_anchor=(1.015, 0.5), frameon=False, fontsize=10)
    fig.text(
        0.045,
        0.045,
        "Scores use matched test parents. Control points average regimes equally. The dashed line connects Pareto-efficient policies.",
        fontsize=10,
        color=MUTED,
    )
    save(fig, folder, "comparison")


def scaling(rows, folder):
    budgets = sorted({r.meta["budget"] for r in rows if r.meta["group"] == "scaling"})
    regimes = list(dict.fromkeys(r.regime for r in rows))
    fig = canvas(
        "02    /    ACQUISITION",
        "How much does a fork buy?",
        "Mean displacement CF R² across regimes, with the same mixture head and update count at each budget.",
    )
    warm = next(r.meta["warm_start"] for r in rows if r.meta["label"] == "ensemble")
    for col, (title, method, label, color, caption) in enumerate(
        [
            (
                "Which exact forks to query",
                "ensemble",
                "Active ensemble",
                PURPLE,
                f"The first {warm} random pairs train the ensemble and count toward P.",
            ),
            (
                "Can logged pairs replace resets?",
                "pseudo_fork",
                "Zero-reset pseudo-forks",
                TEAL,
                "Pseudo-pairs share one episode and a persistent disturbance.",
            ),
        ]
    ):
        left = 0.074 + col * 0.49
        ax = fig.add_axes([left, 0.4, 0.372, 0.303])
        ax.set_title(title, loc="left", pad=19, fontsize=16)
        for key, text, c, style in [("random", "Random exact", BLUE, "--"), (method, label, color, "-")]:
            vals = [metric(rows, key, "cf_r2", budget=b) for b in budgets]
            ax.plot(np.arange(len(budgets)), vals, ls=style, lw=2.6, marker="o", ms=8, color=c, label=text)
        ax.set_xticks(np.arange(len(budgets)), budgets)
        ax.set_xlabel("Pair budget P", labelpad=8)
        ax.set_ylabel("CF R² (%) ↑")
        ax.grid(axis="y", color=GRID)
        ax.margins(0.08, 0.25)
        ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.44), fontsize=11)
        fig.text(left, 0.222, caption, fontsize=10.5, color=MUTED)
        fig.text(
            left,
            0.164,
            f"Difference from random at P = {budgets[-1]}  (percentage points)",
            fontsize=10.5,
            weight="bold",
        )
        for j, r in enumerate(regimes):
            delta = metric(rows, method, "cf_r2", r, budgets[-1]) - metric(
                rows, "random", "cf_r2", r, budgets[-1]
            )
            x = left + 0.035 + 0.076 * j
            fig.text(x, 0.114, NAMES[r], fontsize=9.3, ha="center", color=MUTED)
            fig.text(
                x,
                0.068,
                f"{delta:+.1f}",
                fontsize=14,
                ha="center",
                color=TEAL if delta > 0 else AMBER,
                weight="bold",
            )
    save(fig, folder, "fork_scaling")


def replay(rows, root, folder):
    saved = torch.load(root / "cube_demo.pt", map_location="cpu", weights_only=True)
    cfg = saved["cfg"]
    spec = cfg["regimes"]["cube_contact"]
    if not all(
        r.seed == cfg["seed"] and r.meta["backend"] == saved["backend"]
        for r in rows
        if r.regime == "cube_contact"
    ):
        raise ValueError("Mismatched checkpoint and metric cohort")
    options = dict(
        spec["kwargs"],
        prefer_mujoco=saved["backend"] == "mujoco",
        require_mujoco=saved["backend"] == "mujoco",
    )
    env = ENV_REGISTRY.build(spec["env"], **options)
    try:
        # CPU replay is portable, and images are regenerated by the live simulator.
        device = torch.device("cpu")
        enc, reg = cfg["encoder"], cfg["regularizer"]
        policies = []
        for key in ("cwm_intact_direct", "hmi_intact_subspace"):
            wm = VisualJEPAWorldModel(
                enc["name"],
                enc["kwargs"],
                reg["name"],
                reg["kwargs"],
                env.action_dim,
                env.readout_dim,
                hidden_dim=128,
                residual_readout=True,
            )
            mode = cfg["controllers"][key]["mode"]
            module = CounterfactualPolicy(wm, controller=build_actor(cfg, wm, key, mode), readout_mode=mode)
            module.load_state_dict(saved["weights"][key])
            policies.append(module.eval())
        horizon = cfg["eval"]["horizon"]
        # Find the first illustrative contrast in ledger order, never optimize the reported metrics on it.
        index = 0
        for i in range(len(saved["indices"])):
            plan = load_demo_inputs(saved, i, device)
            err = [rollout(env, p, plan, spec, horizon)[0] for p in policies]
            if err[0].min() > spec["tolerance"] and err[1][-1, 0] <= spec["tolerance"]:
                index = i
                break
        plan = load_demo_inputs(saved, index, device)
        films = [rollout(env, p, plan, spec, horizon, render=True) for p in policies]
    finally:
        if hasattr(env, "close"):
            env.close()
    tag = "OGBench Cube  /  MuJoCo" if saved["backend"] == "mujoco" else "Cube  /  analytic fallback"
    fig = canvas(
        "03    /    CLOSED LOOP",
        tag,
        f"Selected test parent {saved['indices'][index]}   ·   identical hidden offset   ·   gold goal marker   ·   {1000 * spec['tolerance']:.0f} mm tolerance",
    )
    count = horizon + 1
    for i, (err, images) in enumerate(films):
        y = 0.473 - i * 0.32
        c = [BLUE, TEAL][i]
        fig.text(0.044, y + 0.18, ["V3    CWM", "V4    Subspace"][i], color=c, fontsize=13, weight="bold")
        fig.text(0.044, y + 0.135, ["+ INTACT", "HMI + INTACT"][i], color=MUTED, fontsize=11)
        fig.text(0.044, y + 0.06, f"{err[-1, 0] * 1000:.1f} mm", fontsize=18, weight="bold", color=c)
        fig.text(0.044, y + 0.028, "final error", fontsize=10, color=MUTED)
        for j, img in enumerate(images):
            ax = fig.add_axes([0.182 + 0.776 * j / count, y, 0.756 / count, 0.269])
            ax.imshow(img)
            ax.axis("off")
            if not i:
                ax.set_title("Start" if not j else f"Command {j}", fontsize=11, pad=8)
    fig.text(
        0.045,
        0.076,
        "The controller sees 64 × 64 RGB. These 256 × 256 frames are rendered after each command. The goal marker appears only in the replay.",
        fontsize=11,
        color=MUTED,
    )
    save(fig, folder, "cube_rollout")
    rng = np.random.default_rng(cfg["seed"])
    fig = plt.figure(figsize=(16, 4.5))
    fig.text(0.045, 0.83, "Dynamic visual distractors", fontsize=23, weight="bold")
    fig.text(
        0.045,
        0.73,
        "The same subspace trajectory with fresh texture and brightness noise on each frame. This strip illustrates the corruption only.",
        fontsize=12,
        color=MUTED,
    )
    for j, img in enumerate(films[1][1]):
        ax = fig.add_axes([0.045 + 0.915 * j / count, 0.05, 0.89 / count, 0.61])
        ax.imshow(apply_dynamic_distractor(img, rng))
        ax.axis("off")
    save(fig, folder, "dynamic_distractors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/v4_benchmark"))
    root = parser.parse_args().run_dir
    torch.set_num_threads(4)
    folder = root / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    rows = ResultStore(root / "metrics.jsonl").load_all()
    verify(rows)
    quantitative(rows, folder)
    scaling(rows, folder)
    replay(rows, root, folder)
    print(f"Saved figures in {folder}")


if __name__ == "__main__":
    main()
