"""Recreate V6 slides from verified records, saved patch diagnostics and live physics."""

import argparse
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import torch
import yaml

from .. import ENV_REGISTRY
from ..envs import StateSnapshot
from ..eval import ResultStore
from .replay_v6 import original_commands, replay_first
from .make_demo_visuals import INK, MUTED, GRID, BLUE, TEAL, AMBER, PURPLE, canvas, save
from .report_v6 import (
    V6,
    V5,
    M4,
    RD,
    DIRECT,
    CWM,
    RIGID,
    DEN,
    MOE,
    PREDICTION,
    LABELS,
    NAMES,
    aggregate,
    index,
)


STEMS = ("dinov3_causal_heatmaps", "dinov3_foundation_benchmark", "unified_v6_control", "cube_dual_rollout")
COLORS = [BLUE, PURPLE, AMBER, TEAL]
ACTORS = [RD, M4, V5, V6]


def scene(fig, x, y, w, frame):
    ax = fig.add_axes([x, y, w, w * 16 / 9])
    ax.imshow(frame, interpolation="lanczos")
    ax.set_axis_off()
    return ax


def heatmaps(root, folder, cfg, rows):
    cases = torch.load(root / "heatmap_cases.pt", map_location="cpu", weights_only=True)
    examples = {r.meta["label"]: r.metrics for r in rows if r.meta["group"] == "example"}
    spec = cfg["regimes"]["cube_contact"]
    env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
    fig = canvas(
        "V6    /    01    /    FROZEN DINOV3",
        "Which motion survives a change of action?",
        "OGBench Cube-Contact    ·    ViT-S/16    ·    10 × 10 patch grid    ·    No contact labels, boxes or alternate outcomes enter the gate",
    )
    # Both innovation columns use one linear color range. No per-row boosting.
    vmax = max(float(c["changes"].max()) for c in cases)
    energy = LinearSegmentedColormap.from_list(
        "innovation", ["#142441", "#352773", "#a02f72", "#fc7e34", "#ffee8d"]
    )
    retention = LinearSegmentedColormap.from_list(
        "retention", ["#101f34", "#164970", "#008685", "#68d9ab", "#f1ff99"]
    )
    w = 0.122
    xs = [0.044 + 0.129 * i for i in range(6)]
    for x, label in zip(
        xs, ["Parent", "Factual hit", "Patch change", "Retention", "Retained change", "Actual alternative"]
    ):
        fig.text(x + w / 2, 0.766, label, ha="center", fontsize=11.5, weight="bold")
    fig.text(0.835, 0.766, "Error per event", fontsize=11.5, weight="bold")
    try:
        commands = original_commands(env, cases, cfg["seeds"][0])
        for i, (case, key) in enumerate(zip(cases, ["hit_to_no", "hit_to_hit"])):
            y = 0.486 - 0.304 * i
            m = examples[key]
            if m["parent_index"] != case["index"]:
                raise ValueError("Heatmap and ledger refer to different events")
            snap = StateSnapshot(case["state"].numpy(), {"integration": case["integration"].numpy()})
            env.restore_snapshot(snap)
            before = env.render(size=256)
            branch = []
            for side, command in zip(("a", "b"), commands[case["index"]]):
                env.restore_snapshot(snap)
                result = env.step_with_disturbance(command, case["eps"].numpy())
                if bool(result.info["contact"]) != (side == "a" or i == 1):
                    raise ValueError("Contact stratum did not replay")
                branch.append(env.render(size=256))
            np.testing.assert_array_equal(result.next_state, case["target"].numpy())
            scene(fig, xs[0], y, w, before)
            scene(fig, xs[1], y, w, branch[0])
            scene(fig, xs[5], y, w, branch[1])
            for j, field in enumerate(("changes", "ratio", "kept")):
                ax = scene(fig, xs[2 + j], y, w, branch[0])
                ax.imshow(
                    case[field].numpy(),
                    extent=(-0.5, 255.5, 255.5, -0.5),
                    interpolation="bilinear",
                    vmin=0,
                    vmax=1 if j == 1 else vmax,
                    cmap=retention if j == 1 else energy,
                    alpha=0.70,
                )
            event = ["Hit → No", "Hit → Hit"][i]
            fig.text(
                0.044,
                y + 0.232,
                f"{event}    /    Test parent {case['index']}",
                fontsize=12,
                weight="bold",
                color=TEAL,
            )
            fig.text(
                0.835,
                y + 0.18,
                f"{100 * m['retained_fraction']:.1f}%",
                fontsize=21,
                weight="bold",
                color=TEAL,
            )
            fig.text(0.835, y + 0.147, "patch change retained", fontsize=10, color=MUTED)
            for j, (method, label, c) in enumerate([(RIGID, "Rigid CWM", BLUE), (DEN, "Spatial gate", TEAL)]):
                fig.text(0.835, y + 0.085 - 0.061 * j, label, fontsize=10.2, color=c)
                fig.text(
                    0.969,
                    y + 0.085 - 0.061 * j,
                    f"{m[method + '_error_mm']:.2f} mm",
                    ha="right",
                    fontsize=11.5,
                    weight="bold",
                    color=c,
                )
    finally:
        env.close()
    for x, cmap, caption, high in [
        (0.044, energy, "Patch change  /  RMS", f"{vmax:.3f}"),
        (0.35, retention, "Retention  /  fraction", "1"),
    ]:
        fig.text(x, 0.118, caption, fontsize=10.3, weight="bold")
        ax = fig.add_axes([x + 0.014, 0.083, 0.186, 0.014])
        ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto")
        ax.set_axis_off()
        fig.text(x, 0.082, "0", fontsize=9.5)
        fig.text(x + 0.206, 0.082, high, fontsize=9.5)
    fig.text(0.616, 0.117, "Seed 0 examples selected by motion and retention.", fontsize=10.7, color=MUTED)
    fig.text(0.616, 0.08, "The alternative is shown for evaluation only.", fontsize=10.7, color=MUTED)
    fig.text(
        0.044,
        0.03,
        "Overlays interpolate patch values on the factual frame. Both change maps share one scale. The model sees native 160 × 160 images.",
        fontsize=10.2,
        color=MUTED,
    )
    save(fig, folder, STEMS[0])


def dual_replay(root, folder, rows):
    fig = canvas(
        "V6    /    04    /    CLOSED LOOP",
        "Two physical regimes, one unified controller",
        "First eligible goal per task    ·    Seed 0    ·    Same initial snapshot and hidden disturbance    ·    Gold ring marks the goal",
    )
    for col, name in enumerate(("cube_contact", "cube_gain")):
        parent, spec, films = replay_first(root, name, render=True)
        left = 0.044 + 0.474 * col
        metrics = {
            r.meta["label"]: r.metrics for r in rows if r.meta["group"] == "replay" and r.regime == name
        }
        fig.text(left, 0.729, NAMES[name], fontsize=17, weight="bold")
        obj = "gripper" if col else "cube"
        fig.text(
            left,
            0.688,
            f"Parent {parent}    /    {obj} target    /    {spec['tolerance'] * 1000:.0f} mm tolerance",
            fontsize=11,
            color=MUTED,
        )
        for row, (key, color) in enumerate(((CWM, BLUE), (V6, TEAL))):
            errors, frames = films[key]
            np.testing.assert_allclose(
                errors[:, 0] * 1000,
                [metrics[key][f"error_t{j}_mm"] for j in range(1, len(frames))],
                atol=1e-5,
            )
            y = 0.422 - 0.272 * row
            fig.text(left, y + 0.176, LABELS[key], weight="bold", color=color, fontsize=13)
            fig.text(
                left + 0.433,
                y + 0.176,
                f"Final error    {errors[-1, 0] * 1000:.1f} mm",
                weight="bold",
                color=color,
                fontsize=12,
                ha="right",
            )
            for j, img in enumerate(frames):
                x = left + 0.0875 * j
                scene(fig, x, y, 0.0835, img)
                caption = "Start" if not j else f"t{j}   {errors[j - 1, 0] * 1000:.1f} mm"
                fig.text(x + 0.04175, y - 0.031, caption, ha="center", fontsize=9.5, color=MUTED)
    fig.text(
        0.044,
        0.048,
        "Live 256 × 256 MuJoCo replay with saved compact policies. The controllers receive unmarked 64 × 64 RGB. Trajectories continue after first success.",
        fontsize=10.7,
        color=MUTED,
    )
    save(fig, folder, STEMS[3])


def statistic(row, field):
    return row.metrics[field + "_mean"], row.metrics[field + "_std"]


def foundation(lookup, folder):
    fig = canvas(
        "V6    /    02    /    FOUNDATION MODEL",
        "Can a frozen backbone support counterfactual prediction?",
        "Matched MuJoCo events    ·    Compact 64 × 64 vs frozen DINOv3 160 × 160    ·    Three paired seeds    ·    Mean ± sample SD",
    )
    tasks = ("cube_contact", "cube_gain")
    systems = ("compact", "dino")
    fig.text(0.045, 0.752, "Displacement   /   CF R² (%) ↑", fontsize=16, weight="bold")
    grid = np.array(
        [[statistic(lookup[s, t, k], "cf_r2") for t in tasks for s in systems] for k in PREDICTION]
    )
    ax = fig.add_axes([0.156, 0.217, 0.377, 0.43])
    # A diverging map preserves the full negative range of rigid baselines.
    cmap = LinearSegmentedColormap.from_list("scores", ["#de8762", "#fcf4ec", "#d3ece8", "#006b64"])
    norm = TwoSlopeNorm(vmin=min(-1, grid[:, :, 0].min()), vcenter=0, vmax=max(1, grid[:, :, 0].max()))
    ax.imshow(grid[:, :, 0], aspect="auto", cmap=cmap, norm=norm)
    ax.set_yticks(range(7), [LABELS[k] for k in PREDICTION], fontsize=11.6)
    ax.set_xticks(range(4), ["Compact", "DINOv3"] * 2, fontsize=11)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    for col, t in enumerate(tasks):
        fig.text(0.25 + col * 0.1885, 0.698, NAMES[t], ha="center", weight="bold", fontsize=12)
    for (i, j), value in np.ndenumerate(grid[:, :, 0]):
        color = "white" if norm(value) > 0.84 else INK
        ax.text(
            j,
            i - 0.13,
            f"{value:.1f}",
            ha="center",
            va="center",
            color=color,
            fontsize=12,
            weight="bold" if value == grid[:, j, 0].max() else "normal",
        )
        ax.text(j, i + 0.22, f"± {grid[i, j, 1]:.1f}", ha="center", va="center", color=color, fontsize=9.4)
    ax.axvline(1.5, c="white", lw=4)
    for pos in (2.5, 4.5):
        ax.axhline(pos, c="white", lw=3)
    fig.text(
        0.045,
        0.15,
        "Denoised spatial uses zero forks. Nearest uses logged pairs without branch resets.",
        fontsize=10.4,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.107,
        "Negative R² indicates higher error than predicting the test mean.",
        fontsize=10.4,
        color=MUTED,
    )
    fig.text(0.599, 0.752, "Cube-Contact   /   Hit → No RMSE (mm) ↓", fontsize=15, weight="bold")
    ax = fig.add_axes([0.685, 0.52, 0.249, 0.191])
    for i, s in enumerate(systems):
        stats = np.array(
            [statistic(lookup[s, "cube_contact", k], "hit_to_no_rmse_mm") for k in (RIGID, DEN, MOE)]
        )
        y = np.arange(3) + (i - 0.5) * 0.365
        ax.barh(
            y,
            stats[:, 0],
            height=0.31,
            xerr=stats[:, 1],
            color=[BLUE, TEAL][i],
            error_kw=dict(ecolor=INK, capsize=2, lw=1.2),
            label=["Compact", "Frozen DINOv3"][i],
        )
        for j, (v, sd) in enumerate(stats):
            ax.text(v + sd + 0.75, y[j], f"{v:.1f}", va="center", color=INK, fontsize=10.4, weight="bold")
    ax.set_yticks(range(3), ["Rigid CWM", "Spatial gate", "V5 Mixture"], fontsize=10.5)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.invert_yaxis()
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.4, -0.29), fontsize=10.6)
    fig.text(0.599, 0.403, "Image-goal control   /   Success (%) ↑", fontsize=15, weight="bold")
    ax = fig.add_axes([0.618, 0.164, 0.329, 0.20])
    for i, s in enumerate(systems):
        stats = np.array(
            [statistic(lookup[s, t, k], "success_pct") for t in tasks for k in (DIRECT, CWM, V6)]
        )
        x = np.array([0, 1, 2, 3.5, 4.5, 5.5]) + (i - 0.5) * 0.383
        ax.bar(
            x,
            stats[:, 0],
            width=0.34,
            color=[BLUE, TEAL][i],
            yerr=stats[:, 1],
            error_kw=dict(ecolor=INK, capsize=2, lw=1),
        )
    ax.set_xticks([0, 1, 2, 3.5, 4.5, 5.5], ["INTACT", "CWM", "Unified"] * 2, fontsize=10)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 108)
    ax.grid(axis="y", color=GRID)
    for i, t in enumerate(tasks):
        fig.text(0.694 + i * 0.175, 0.096, NAMES[t], ha="center", fontsize=11, weight="bold")
    fig.text(
        0.045,
        0.042,
        "Readout prediction uses factual state calibration. Unified control uses only features and actions. CWM in the control panel denotes CWM + INTACT.",
        fontsize=10.4,
        color=MUTED,
    )
    save(fig, folder, STEMS[1])


def unified(lookup, folder, cfg):
    fig = canvas(
        "V6    /    03    /    COMPACT CONTROL",
        "From a single observed action to four-step control",
        "Shared 64 × 64 visual model    ·    First action matches V4 Subspace exactly    ·    Three paired seeds    ·    Mean ± sample SD",
    )
    regimes = list(cfg["regimes"])
    c = lambda r, k: lookup["compact", r, k]
    fig.text(0.045, 0.739, "Closed-loop success (%) ↑", weight="bold", fontsize=15)
    ax = fig.add_axes([0.072, 0.47, 0.871, 0.234])
    for j, (k, color) in enumerate(zip(ACTORS, COLORS)):
        stats = np.array([statistic(c(r, k), "success_pct") for r in regimes])
        pos = np.arange(len(regimes)) + (j - 1.5) * 0.195
        ax.bar(
            pos,
            stats[:, 0],
            color=color,
            width=0.173,
            label=LABELS[k],
            yerr=stats[:, 1],
            error_kw=dict(capsize=2.2, lw=1.2, ecolor=INK),
        )
        for x, (value, sd) in zip(pos, stats):
            ax.text(x, value + sd + 2, f"{value:.1f}", ha="center", fontsize=9.4, color=color, weight="bold")
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(range(len(regimes)), [NAMES[r] for r in regimes], fontsize=11.5)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.069), ncol=4, fontsize=10.6)
    ax.margins(x=0.025)
    fig.text(0.045, 0.363, "Macro success vs. RGB latency", weight="bold", fontsize=14.5)
    ax = fig.add_axes([0.086, 0.123, 0.342, 0.194])
    points = []
    for k, color, marker in zip(ACTORS, COLORS, "s^oD"):
        x, sx = statistic(c("macro", k), "b1_latency_ms")
        y, sy = statistic(c("macro", k), "success_pct")
        points.append((x, y))
        ax.errorbar(x, y, xerr=sx, yerr=sy, color=color, marker=marker, ms=8, mec="white", capsize=3, lw=1.5)
    frontier = []
    for x, y in sorted(points):
        if not frontier or y > frontier[-1][1]:
            frontier.append((x, y))
    ax.plot(*zip(*frontier), zorder=0, color=MUTED, ls="--", lw=1)
    ax.set_ylabel("Success (%)")
    ax.set_xlabel("B1 mean (ms)")
    ax.margins(0.12, 0.15)
    ax.grid(color=GRID)
    fig.text(0.525, 0.363, "Instantaneous error / success tolerance ↓", weight="bold", fontsize=14.5)
    ax = fig.add_axes([0.568, 0.123, 0.376, 0.194])
    time = np.arange(1, 5)
    for j, (k, color, marker) in enumerate(zip(ACTORS, COLORS, "s^oD")):
        stats = np.array([statistic(c("macro", k), f"normalized_t{t}") for t in time])
        ax.errorbar(
            time + (j - 1.5) * 0.042,
            stats[:, 0],
            yerr=stats[:, 1],
            color=color,
            marker=marker,
            lw=2.1,
            ms=6,
            capsize=3,
        )
    ax.grid(axis="y", color=GRID)
    ax.axhline(1, color=MUTED, ls="--", lw=1)
    ax.set_xticks(time)
    ax.set_ylabel("Normalized error")
    ax.set_xlabel("Command")
    fig.text(
        0.045,
        0.026,
        "Dashed lines show the efficient frontier among these policies (left) and one tolerance unit (right). Rollouts continue after first success.",
        fontsize=10.5,
        color=MUTED,
    )
    save(fig, folder, STEMS[2])


def render(root, sync_docs=False):
    torch.set_num_threads(4)
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    rows = ResultStore(root / "metrics.jsonl").load_all()
    raw = [r for r in rows if r.seed >= 0]
    if list(aggregate(raw, cfg)) != [r for r in rows if r.seed < 0]:
        raise ValueError("Stale paired statistics")
    lookup = index(rows)
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    heatmaps(root, folder, cfg, raw)
    foundation(lookup, folder)
    unified(lookup, folder, cfg)
    dual_replay(root, folder, raw)
    files = [folder / f"{stem}.{ext}" for stem in STEMS for ext in ("png", "pdf")]
    files.extend(
        root / name
        for name in (
            "summary.md",
            "metrics.jsonl",
            "tables.tex",
            "config.yaml",
            "heatmap_cases.pt",
            "cube_contact_demo.pt",
            "cube_gain_demo.pt",
        )
    )
    with ZipFile(root / "presentation_v6.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root))
    if sync_docs:
        docs = Path("docs")
        docs.mkdir(exist_ok=True)
        for path in files:
            if path.suffix == ".png":
                copyfile(path, docs / path.name)
    print(f"Saved four PNG/PDF pairs and {len(files)} archive members in {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/v6_benchmark"))
    parser.add_argument("--sync-docs", action="store_true")
    args = parser.parse_args()
    render(args.run_dir, args.sync_docs)
