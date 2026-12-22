"""Presentation plots from paired ledger rows and the first eligible live Cube replay."""

import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import torch
import yaml

from .. import ENV_REGISTRY
from ..envs.renderer import apply_dynamic_distractor
from ..eval import ResultStore
from ..models import CounterfactualPolicy, VisualJEPAWorldModel
from .benchmark_training import build_actor
from .make_demo_visuals import INK, MUTED, GRID, BLUE, TEAL, AMBER, PURPLE, canvas, save
from .report_v5 import aggregate, NAMES
from .rollouts import load_demo_inputs, rollout

STEMS = ("comparison", "fork_scaling", "belief_horizon", "cube_rollout", "dynamic_distractors")
REGIMES = tuple(k for k in NAMES if k != "macro")
M4 = "hmi_intact_subspace"
V5 = "subspace_belief_v5"
MOE = "hmi_moe_v5"


def lookup(rows):
    index = {
        (r.regime, r.meta["label"], r.meta["budget"] if r.meta["source_group"] == "scaling" else 0): r.metrics
        for r in rows
        if r.meta["primary"]
    }

    def stat(label, key="cf_r2", regime="macro", budget=0):
        m = index[regime, label, budget]
        return m[key + "_mean"], m[key + "_std"]

    return stat


def comparison(stat, folder, cfg):
    fig = canvas(
        "V5    /    01    /    PERFORMANCE",
        "Prediction, contact errors and closed-loop control",
        f"Three paired seeds    ·    {cfg['data']['test']} held-out parents per regime and seed    ·    Mean ± one sample SD    ·    64 × 64 RGB",
    )
    methods = [
        "rigid_cwm",
        "hmi_0",
        "hmi_sparse",
        "hmi_0_denoised",
        "hmi_moe",
        MOE,
        "geometry_bounded",
        "geometry_moe",
        "geometry_smooth",
    ]
    labels = [
        "Rigid CWM",
        "HMI-0",
        "HMI-Sparse",
        "V4 Denoised",
        "V4 Mixture",
        "V5 Mixture",
        "Bounded",
        "V4 Unwarp",
        "V5 Smooth",
    ]
    fig.text(0.045, 0.753, "Displacement   /   CF R² (%) ↑", fontsize=16, weight="bold")
    ax = fig.add_axes([0.143, 0.145, 0.399, 0.51])
    grid = np.array([[stat(m, regime=r) for r in REGIMES] for m in methods])
    norm = TwoSlopeNorm(vmin=min(-1, grid[:, :, 0].min()), vcenter=0, vmax=max(1, grid[:, :, 0].max()))
    colors = LinearSegmentedColormap.from_list("scores", ["#d98161", "#fbf4ee", "#e1f1ee", "#006c65"])
    ax.imshow(grid[:, :, 0], aspect="auto", cmap=colors, norm=norm)
    ax.set_xticks(
        range(5), ["DriftBoat", "GainReach", "Contact\nPush", "Cube\nContact", "Cube\nGain"], fontsize=10.5
    )
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels, fontsize=11)
    ax.tick_params(length=0, pad=9)
    for i, row in enumerate(grid):
        for j, (mean, sd) in enumerate(row):
            col = "white" if norm(mean) > 0.83 else INK
            ax.text(
                j,
                i - 0.12,
                f"{mean:.1f}",
                ha="center",
                va="center",
                fontsize=11.5,
                weight="bold" if mean == grid[:, j, 0].max() else "normal",
                color=col,
            )
            ax.text(j, i + 0.21, f"± {sd:.1f}", ha="center", va="center", fontsize=8.6, color=col)
    for y in (2.5, 5.5):
        ax.axhline(y, color="white", lw=3)
    fig.text(
        0.045,
        0.092,
        "Bottom three rows use A-JEPA + IDM with the same V4 transport family.",
        color=MUTED,
        fontsize=10.4,
    )
    fig.text(
        0.045,
        0.049,
        "Negative R² indicates higher error than predicting the test mean.",
        color=MUTED,
        fontsize=10.4,
    )

    fig.text(0.595, 0.753, "Cube-Contact   /   Hit → No RMSE (mm) ↓", fontsize=15, weight="bold")
    ax = fig.add_axes([0.691, 0.537, 0.235, 0.19])
    vals = np.array([stat(m, "hit_to_no_rmse_mm", "cube_contact") for m in methods[:6]])
    ax.barh(
        range(6),
        vals[:, 0],
        xerr=vals[:, 1],
        color=[BLUE] * 3 + [PURPLE] * 2 + [TEAL],
        height=0.57,
        error_kw=dict(ecolor=INK, capsize=2.5, lw=1.3),
    )
    ax.set_yticks(range(6), labels[:6], fontsize=10)
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.tick_params(length=0, pad=8)
    for i, (v, s) in enumerate(vals):
        ax.text(v + s + 0.022 * vals.max(), i, f"{v:.1f}", va="center", fontsize=10.5, weight="bold")
    fig.text(0.595, 0.469, "Macro success vs. batch-one latency", fontsize=15, weight="bold")
    ax = fig.add_axes([0.635, 0.152, 0.17, 0.275])
    points = []
    for m, label, c, marker in [
        ("intact_direct", "INTACT", MUTED, "o"),
        ("cwm_intact_direct", "CWM", BLUE, "s"),
        ("hmi_intact_direct", "V3 HMI (Rd.)", "#508bc6", "^"),
        ("belief_hmi_intact_direct", "V4 EMA", AMBER, "D"),
        (M4, "V4 Subspace", PURPLE, "P"),
        (V5, "V5 Precision", TEAL, "X"),
    ]:
        x, sx = stat(m, "b1_latency_ms")
        y, sy = stat(m, "success_pct")
        points.append((x, y))
        ax.errorbar(
            x,
            y,
            xerr=sx,
            yerr=sy,
            fmt=marker,
            color=c,
            capsize=3,
            ms=15 if marker == "^" else 8 if marker == "D" else 10,
            mfc="none" if marker == "^" else c,
            mec=c if marker == "^" else "white",
            mew=1,
            label=label,
            lw=1.4,
        )
    frontier = []
    for x, y in sorted(points):
        if not frontier or y > frontier[-1][1]:
            frontier.append((x, y))
    ax.plot(*zip(*frontier), ls="--", color=MUTED, zorder=0, lw=1.0)
    ax.grid(color=GRID)
    ax.set_xlabel("B1 mean (ms) ↓")
    ax.set_ylabel("Success (%) ↑")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=10.1)
    fig.text(
        0.595,
        0.049,
        "Dashed line connects efficient policies among the six shown.",
        fontsize=10.4,
        color=MUTED,
    )
    save(fig, folder, "comparison")


def scaling(stat, folder, cfg):
    fig = canvas(
        "V5    /    02    /    FORK ACQUISITION",
        "Which interventions improve prediction?",
        "Macro CF R² across five regimes    ·    Matched V4 mixture and training steps at each budget    ·    Mean ± SD across three seeds",
    )
    budgets = cfg["eval"]["budgets"]
    methods = [
        ("Query selection", "ensemble", "V4 Ensemble", "d_optimal_active", "V5 D-optimal"),
        ("Persistent episode logs", "pseudo_fork", "V4 Nearest", "contrastive_pseudo_fork", "V5 Contrastive"),
    ]
    for col, (title, old, olabel, new, nlabel) in enumerate(methods):
        left = 0.072 + col * 0.49
        ax = fig.add_axes([left, 0.40, 0.386, 0.303])
        ax.set_title(title, loc="left", pad=19, fontsize=16)
        for ofs, (key, text, c, marker) in enumerate(
            [("random", "Random exact", BLUE, "s"), (old, olabel, PURPLE, "^"), (new, nlabel, TEAL, "o")]
        ):
            values = np.array([stat(key, budget=b) for b in budgets])
            ax.errorbar(
                np.arange(len(budgets)) + 0.04 * (ofs - 1),
                values[:, 0],
                yerr=values[:, 1],
                lw=2.2,
                marker=marker,
                ls="--" if not ofs else "-",
                color=c,
                ms=7,
                capsize=4,
                label=text,
            )
        ax.set_xticks(np.arange(len(budgets)), budgets)
        ax.set_xlabel("Pair budget", labelpad=7)
        ax.set_ylabel("CF R² (%) ↑")
        ax.grid(axis="y", color=GRID)
        ax.margins(0.1, 0.16)
        ax.legend(
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(0.5, -0.22),
            frameon=False,
            fontsize=10.5,
            columnspacing=1.0,
        )
        caption = (
            f"The first {cfg['eval']['warm_start']} random purchases count toward the budget."
            if not col
            else "Pseudo-pairs require no simulator resets within an episode."
        )
        fig.text(left, 0.232, caption, color=MUTED, fontsize=10.7)
        fig.text(
            left,
            0.171,
            f"{nlabel} minus random at P = {budgets[-1]}  (percentage points)",
            weight="bold",
            fontsize=10.8,
        )
        for j, r in enumerate(REGIMES):
            delta = (
                stat(new, regime=r, budget=budgets[-1])[0] - stat("random", regime=r, budget=budgets[-1])[0]
            )
            x = left + 0.032 + 0.079 * j
            fig.text(x, 0.119, NAMES[r], ha="center", fontsize=9.5, color=MUTED)
            fig.text(
                x,
                0.072,
                f"{delta:+.1f}",
                ha="center",
                fontsize=15,
                color=TEAL if delta > 0 else AMBER,
                weight="bold",
            )
    bounds = [ax.get_ylim() for ax in fig.axes]
    for ax in fig.axes:
        ax.set_ylim(min(b[0] for b in bounds), max(b[1] for b in bounds))
    save(fig, folder, "fork_scaling")


def horizon(stat, folder, cfg):
    fig = canvas(
        "V5    /    03    /    DISTURBANCE BELIEF",
        "How does goal error change after each command?",
        "Instantaneous distance ÷ success tolerance    ·    Lower is better    ·    Mean ± SD across three paired seeds",
    )
    steps = np.arange(1, cfg["eval"]["horizon"] + 1)
    for i, r in enumerate(("macro", *REGIMES)):
        ax = fig.add_axes([0.073 + 0.317 * (i % 3), 0.493 - 0.331 * (i // 3), 0.246, 0.215])
        ax.set_title("Five-regime macro" if r == "macro" else NAMES[r], loc="left", fontsize=14, pad=9)
        for j, (key, label, c, marker) in enumerate(
            [
                ("hmi_intact_direct", "V3 HMI + INTACT (readout)", BLUE, "s"),
                (M4, "V4 Subspace", PURPLE, "^"),
                (V5, "V5 Precision", TEAL, "o"),
            ]
        ):
            vals = np.array([stat(key, f"normalized_t{t}", r) for t in steps])
            ax.errorbar(
                steps + 0.045 * (j - 1),
                vals[:, 0],
                yerr=vals[:, 1],
                lw=2,
                marker=marker,
                ms=6.5,
                capsize=3,
                color=c,
                label=label,
            )
        ax.axhline(1, color=AMBER, ls="--", lw=1.3)
        ax.grid(axis="y", color=GRID)
        ax.set_xticks(steps)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0.77, steps[-1] + 0.23)
        if not i:
            fig.legend(
                *ax.get_legend_handles_labels(),
                ncol=3,
                frameon=False,
                loc="center",
                bbox_to_anchor=(0.5, 0.782),
                fontsize=11.5,
            )
        if i % 3 == 0:
            ax.set_ylabel("Error / tolerance")
        if i >= 3:
            ax.set_xlabel("Command")
    fig.text(
        0.045,
        0.05,
        "Dashed line = one tolerance unit. Each panel has its own vertical scale. Episodes continue after first success, so error can rise again.",
        fontsize=11.1,
        color=MUTED,
    )
    save(fig, folder, "belief_horizon")


def replay(raw, root, folder):
    saved = torch.load(root / "cube_demo.pt", map_location="cpu", weights_only=True)
    cfg = saved["cfg"]
    spec = cfg["regimes"]["cube_contact"]
    cohort = [r for r in raw if r.regime == "cube_contact" and r.seed == cfg["seed"]]
    if (
        not cohort
        or saved["backend"] != "mujoco"
        or not all(r.meta["backend"] == saved["backend"] for r in cohort)
    ):
        raise ValueError("Replay checkpoint does not match a real Cube cohort")
    env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
    films = []
    try:
        plan = load_demo_inputs(saved, 0, torch.device("cpu"))
        enc, reg = cfg["encoder"], cfg["regularizer"]
        for key in ("cwm_intact_direct", M4, V5):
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
            policy = CounterfactualPolicy(wm, controller=build_actor(cfg, wm, key, mode), readout_mode=mode)
            policy.load_state_dict(saved["weights"][key])
            films.append(rollout(env, policy.eval(), plan, spec, cfg["eval"]["horizon"], render=True))
    finally:
        env.close()
    fig = canvas(
        "V5    /    04    /    OGBENCH CUBE",
        "Three controllers, one contact trial",
        f"First eligible parent {saved['indices'][0]}    ·    Seed {cfg['seed']}    ·    Same MuJoCo snapshot and disturbance    ·    Gold marker shows the goal",
    )
    count = cfg["eval"]["horizon"] + 1
    for i, ((err, images), label, c) in enumerate(
        zip(films, ["V3 CWM + INTACT", "V4 Subspace", "V5 Precision"], [BLUE, PURPLE, TEAL])
    ):
        y = 0.553 - 0.224 * i
        fig.text(0.054, y + 0.13, label, fontsize=14, weight="bold", color=c)
        fig.text(0.054, y + 0.069, f"{1000 * err[-1, 0]:.1f} mm", fontsize=18, weight="bold")
        fig.text(0.054, y + 0.033, "final error", fontsize=10, color=MUTED)
        for j, img in enumerate(images):
            ax = fig.add_axes([0.247 + 0.14 * j, y, 0.121, 0.213])
            ax.imshow(img)
            ax.axis("off")
            if not i:
                ax.set_title("Start" if not j else f"Command {j}", fontsize=11, pad=7)
    fig.text(
        0.045,
        0.044,
        f"Success tolerance is {spec['tolerance'] * 1000:.0f} mm. Controllers see unmarked 64 × 64 RGB. The simulator renders these 256 × 256 frames separately.",
        fontsize=11,
        color=MUTED,
    )
    save(fig, folder, "cube_rollout")
    fig = plt.figure(figsize=(16, 4.5))
    fig.text(0.045, 0.837, "Dynamic visual distractors", fontsize=23, weight="bold")
    fig.text(
        0.045,
        0.731,
        "V5 Precision replay with independently sampled texture and brightness noise. This illustrates the corruption only.",
        fontsize=12,
        color=MUTED,
    )
    rng = np.random.default_rng(cfg["seed"])
    for j, img in enumerate(films[-1][1]):
        ax = fig.add_axes([0.045 + 0.915 * j / count, 0.055, 0.89 / count, 0.61])
        ax.imshow(apply_dynamic_distractor(img, rng))
        ax.axis("off")
    save(fig, folder, "dynamic_distractors")


def render(root):
    torch.set_num_threads(4)
    folder = root / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    rows = ResultStore(root / "metrics.jsonl").load_all()
    raw = [r for r in rows if r.meta["group"] != "aggregate"]
    summaries = [r for r in rows if r.meta["group"] == "aggregate"]
    if list(aggregate(raw, cfg)) != summaries:
        raise ValueError("Stored paired statistics are stale")
    stat = lookup(summaries)
    comparison(stat, folder, cfg)
    scaling(stat, folder, cfg)
    horizon(stat, folder, cfg)
    replay(raw, root, folder)
    files = [folder / f"{stem}.{ext}" for stem in STEMS for ext in ("png", "pdf")]
    files.extend(
        root / name for name in ("summary.md", "tables.tex", "metrics.jsonl", "config.yaml", "cube_demo.pt")
    )
    with ZipFile(root / "presentation_v5.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root))
    print(f"Saved {len(files)} artifacts in {root / 'presentation_v5.zip'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/v5_benchmark"))
    render(parser.parse_args().run_dir)
