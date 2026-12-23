"""Generate NeurIPS V5.0 Unified 3x2D + 3x3D + Frozen DINOv3 figures for HMI-JEPA."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

from ..envs import ContactPushEnv, GainReachEnv, WallBounceEnv

ROOT = Path("/Users/ericwang/.t3/projects/jepa")
PPU_DIR = ROOT / "results" / "v2_ppu"
V7_DIR = ROOT / "results" / "v7_unified"
VIS_DIR = ROOT / "results" / "visualizations"
FIG_DIR = ROOT / "report" / "figures"
COLLAB_DOCS = Path(
    "/Users/ericwang/.t3/userdata/providers/antigravity/"
    "ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/"
    "antigravity-acp/brain/331fad01-94e6-4a69-a66b-f9c9afa029e4/scratch/hmi-jepa/docs"
)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

COLORS = {
    "oracle": "#555555",
    "ideal_rr": "#8c564b",
    "lewm": "#7f8c8d",      # slate gray
    "cwm": "#d95f02",       # orange
    "fork": "#e6ab02",      # gold
    "a2jepa": "#2ca02c",    # forest green
    "ajepa": "#984ea3",     # purple
    "intact": "#4b5563",    # dark charcoal
    "hmi0": "#1b9e77",      # teal
    "hmi": "#1f5aa6",       # royal blue (ours)
    "hmi_dir": "#0b7285",   # deep cyan-teal
    "ae": "#c0392b",        # crimson
}


def load_json(name: str):
    return json.loads((PPU_DIR / name).read_text())


def load_v7_jsonl():
    rows = []
    for line in (V7_DIR / "metrics.jsonl").read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def agg_records(records, group: str, method: str, metric: str):
    vals = [r["metrics"][metric] for r in records if r["group"] == group and r["method"] == method]
    assert len(vals) > 0, f"Missing ({group}, {method}, {metric})"
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


# ---------------------------------------------------------------------------
# Figure 1: Symmetric 3x2D + 3x3D MuJoCo Benchmark + Upgraded V7 HMI-JEPA
# ---------------------------------------------------------------------------


def make_fig1():
    fig = plt.figure(figsize=(7.2, 3.60))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.12], hspace=0.36, wspace=0.11)

    specs_2d = [
        ("GainReach (2D)", GainReachEnv(lam=1.0), np.array([0.65, -0.75]), "Motor gain fault\n($\\lambda=1$)"),
        ("ContactPush (2D)", ContactPushEnv("actuator_offset"), np.array([-0.15, -0.05, 0.58, 0.02, 0.35]), "Rigid contact\n& ghost hits"),
        ("WallBounce (2D)", WallBounceEnv(near_wall_frac=0.9), np.array([0.30, 0.78]), "Wall reflection\n& excitation"),
    ]
    for i, (title, env, state, subtitle) in enumerate(specs_2d):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(env.render_rgb(state, size=96))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.75)
            sp.set_edgecolor("#777777")
        ax.set_title(title, fontsize=7.2, fontweight="bold", pad=2.5)
        ax.set_xlabel(subtitle, fontsize=6.2, labelpad=2.2)

    specs_3d = [
        ("Cube-Push (3D)", VIS_DIR / "ogbench_cube_sample.png", "UR5e free rigid\ncube contact"),
        ("Scene-Drawer (3D)", VIS_DIR / "ogbench_drawer_sample.png", "UR5e articulated\nsliding drawer"),
        ("Scene-Button (3D)", VIS_DIR / "ogbench_button_sample.png", "UR5e tactile\nlock toggle"),
    ]
    for j, (title, path, subtitle) in enumerate(specs_3d):
        ax = fig.add_subplot(gs[0, 3 + j])
        ax.imshow(np.array(Image.open(path).convert("RGB")))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(1.1)
            sp.set_edgecolor("#1f5aa6")
        ax.set_title(title, fontsize=7.2, fontweight="bold", color="#143f7a", pad=2.5)
        ax.set_xlabel(subtitle, fontsize=6.2, color="#143f7a", labelpad=2.2)

    # Bottom row: Clean vector comparison schematic of CWM vs upgraded HMI-JEPA
    ax = fig.add_subplot(gs[1, :])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.42)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f4f6f9", ec="#333333", tc="#111111", lw=0.9, fs=6.2, bold=False):
        p = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.07",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc, fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, color="#333333", lw=0.85, ls="-"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.25",
                            color=color, lw=lw, ls=ls)
        )

    ax.add_patch(patches.FancyBboxPatch((0.04, 0.08), 3.16, 2.22, boxstyle="round,pad=0.04,rounding_size=0.09",
                                        facecolor="#fff8f3", edgecolor="#d95f02", lw=0.9, ls="--"))
    ax.text(1.62, 2.10, "Prior CWM: Rigid Reuse ($\\mathbf{K}=\\mathbf{I}$)",
            ha="center", va="center", fontsize=7.1, fontweight="bold", color="#b04a00")
    box(0.14, 1.20, 0.96, 0.56, "Obs. Residual\n$r_t = y_{t+1}-\\hat{\\mu}(a)$", fc="white", ec="#d95f02", fs=5.8)
    box(1.28, 1.20, 0.48, 0.56, "$\\times\\,\\mathbf{I}$", fc="#fde6d5", ec="#d95f02", fs=7.2, bold=True)
    box(1.94, 1.20, 1.14, 0.56, "$\\hat{\\mu}(a') + r_t$\n(Rigid shift)", fc="white", ec="#d95f02", fs=5.8)
    arrow(1.12, 1.48, 1.26, 1.48, "#b04a00")
    arrow(1.78, 1.48, 1.92, 1.48, "#b04a00")
    ax.text(1.62, 0.54, "Breaks when physics leaps ($\\rho > 1$):\n• 2D/3D ghost contacts (cube/drawer/btn)\n• Gain sign flips ($\\lambda=1$) & reflections",
            ha="center", va="center", fontsize=5.9, color="#7a2f00")

    ax.add_patch(patches.FancyBboxPatch((3.38, 0.08), 6.58, 2.22, boxstyle="round,pad=0.04,rounding_size=0.09",
                                        facecolor="#f2f7fc", edgecolor="#1f5aa6", lw=1.0))
    ax.text(6.67, 2.10, "HMI-JEPA (Ours): Static-Region Filter + Physical Error Adaptation + Online Hindsight Policy",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color="#143f7a")

    box(3.50, 1.24, 1.32, 0.56, "CoordMoments/DINOv3\n+ IDM $(z_t, a, a', \\hat{\\sigma})$", fc="white", ec="#1f5aa6", fs=5.6)
    box(3.50, 0.28, 1.32, 0.56, "Obs. Residual & Patch\n$r_t,\\; \\Delta\\text{tokens}_t$", fc="white", ec="#1b9e77", fs=5.6)

    box(5.06, 1.24, 1.96, 0.56, "Static-Region Filter\n$k^{\\text{0-fork}}(\\hat{\\sigma}^2-\\hat{\\sigma}_{\\text{floor}}^2)\\odot g_{\\text{patch}}$", fc="#e3f5ef", ec="#1b9e77", fs=5.7, bold=True)
    box(5.06, 0.28, 1.96, 0.56, "Physical Error Adaptation $\\mathcal{T}_\\psi$\n$(\\mathrm{diag}(d_m)+\\mathbf{A}_m)r_t+\\delta_m^{\\text{nl}}$", fc="#dce9f9", ec="#1f5aa6", fs=5.7, bold=True)

    box(7.28, 1.22, 2.54, 0.60, "Counterfactual Imagination\n$\\hat{y}^{\\text{HMI}}(a') = \\hat{\\mu}(z_t, a') + \\mathcal{T}_\\psi$", fc="#1f5aa6", ec="#143f7a", tc="white", fs=6.0, bold=True)
    box(7.28, 0.26, 2.54, 0.62, "Online Hindsight Policy $G_\\eta$\n16D Subspace + Precision Belief ($\\rho_t$)\n0 cand. · 0.70 ms · Zero State Probes", fc="#0b7285", ec="#084c59", tc="white", fs=5.7, bold=True)

    arrow(4.84, 1.52, 5.04, 1.52, "#1b9e77")
    arrow(4.84, 1.38, 5.04, 0.72, "#1f5aa6")
    arrow(4.84, 0.56, 5.04, 0.56, "#1f5aa6")
    arrow(6.04, 1.22, 6.04, 0.86, "#1b9e77", ls="--")
    arrow(7.04, 1.52, 7.26, 1.52, "#1b9e77")
    arrow(7.04, 0.68, 7.26, 1.36, "#1f5aa6")
    arrow(7.04, 0.52, 7.26, 0.54, "#0b7285")

    fig.savefig(FIG_DIR / "fig1_benchmark_and_method.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2, 3, 4: Auxiliary 2D Diagnostic Figures (unchanged verified data)
# ---------------------------------------------------------------------------


def make_fig2():
    v2a = load_json("v2a_pixel_suite.json")
    geom = load_json("v2b_geometry_and_vit.json")["records"]

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.55))
    fig.subplots_adjust(wspace=0.28)

    ax = axes[0]
    rs = v2a["settings"]["reach_smooth"]
    st = rs["state"]
    ms = rs["views"]["joints"]["All"]["methods"]
    entries = [
        ("CWM", st["LeWM"]["mcc"]["mean"], ms["LeWM CWM-Readout"]["mid_delta"]["mean"], ms["LeWM CWM-Readout"]["cf_r2"]["mean"]),
        ("A-JEPA", st["A-JEPA"]["mcc"]["mean"], ms["A-JEPA CWM-Readout"]["mid_delta"]["mean"], ms["A-JEPA CWM-Readout"]["cf_r2"]["mean"]),
        ("Fork-JEPA", st["Fork-JEPA"]["mcc"]["mean"], ms["Fork-JEPA CWM-Readout"]["mid_delta"]["mean"], ms["Fork-JEPA CWM-Readout"]["cf_r2"]["mean"]),
        ("HMI-JEPA\n(Ours)", st["MGT-Sparse"]["mcc"]["mean"], ms["MGT-Sparse Readout"]["mid_delta"]["mean"], ms["MGT-Sparse Readout"]["cf_r2"]["mean"]),
    ]
    x = np.arange(len(entries))
    w = 0.25
    ax.bar(x - w, [e[1] for e in entries], width=w, color=COLORS["ajepa"], label="Axis 1: MCC")
    ax.bar(x, [e[2] for e in entries], width=w, color=COLORS["fork"], label="Axis 2: M-ID-$\\Delta$")
    ax.bar(x + w, [e[3] for e in entries], width=w, color=COLORS["hmi"], label="Axis 3: CF $R^2$")
    ax.axhline(ms["Oracle (No Outcome)"]["cf_r2"]["mean"], color=COLORS["oracle"], lw=1.0, ls="--", label="Oracle")
    ax.annotate("MCC$=0.93$,\nCF $R^2=0.10$!", xy=(1 + w, entries[1][3] + 0.02), xytext=(1.35, 0.56),
                fontsize=6.3, color="#6b237a", ha="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#d8b4e2", lw=0.7, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#6b237a", lw=0.85))
    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in entries], fontsize=7.0)
    ax.set_ylabel("Score (higher is better)")
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("(a) 64$\\times$64 Pixel Tri-Axis Dissociation", fontweight="bold", fontsize=8.5)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=6.1, columnspacing=0.9, borderpad=0.25)

    ax = axes[1]
    groups_spec = [
        ("Boat\nSIGReg", "CNN boat_smooth", "LeWM", "Feature/position"),
        ("Boat\nSADL", "CNN boat_smooth", "SADL", "Feature/position"),
        ("Boat\nA-JEPA", "CNN boat_smooth", "A-JEPA", "Feature/position"),
        ("Gain\nSIGReg", "CNN reach_gain", "LeWM", "Feature/joints"),
        ("Gain\nSADL", "CNN reach_gain", "SADL", "Feature/joints"),
        ("Gain\nA-JEPA", "CNN reach_gain", "A-JEPA", "Feature/joints"),
    ]
    cwm_vals, hmi_vals = [], []
    for _, grp, enc, met in groups_spec:
        c_mu, _ = agg_records(geom, grp, f"{enc} CWM", met)
        m_mu, _ = agg_records(geom, grp, f"{enc} MGT-Sparse", met)
        cwm_vals.append(max(c_mu * 100, -28.0))
        hmi_vals.append(m_mu * 100)

    x2 = np.arange(len(groups_spec))
    w2 = 0.36
    ax.bar(x2 - w2 / 2, cwm_vals, width=w2, color=COLORS["cwm"], label="CWM ($K=I$)")
    ax.bar(x2 + w2 / 2, hmi_vals, width=w2, color=COLORS["hmi"], label="HMI-JEPA ($\\mathcal{T}_\\psi$)")
    ax.axhline(0, color="#888888", lw=0.7)
    ax.axvline(2.5, color="#aaaaaa", lw=0.8, ls=":")
    ax.annotate("Un-warps A-JEPA\n($51\\%\\to 94\\%$)", xy=(2 + w2 / 2, 94.4), xytext=(1.3, 103),
                fontsize=6.0, color="#143f7a", ha="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#a8c4e8", lw=0.6, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#143f7a", lw=0.75))
    ax.annotate("CWM $-151\\%$\n(clipped)", xy=(5 - w2 / 2, -26), xytext=(3.75, -20),
                fontsize=5.8, color="#b04a00", ha="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9),
                arrowprops=dict(arrowstyle="->", color="#b04a00", lw=0.75))
    ax.set_xticks(x2)
    ax.set_xticklabels([g[0] for g in groups_spec], fontsize=6.5)
    ax.set_ylabel("Feature-Space CF $R^2$ (%)")
    ax.set_ylim(-33, 126)
    ax.set_yticks([-20, 0, 20, 40, 60, 80, 100])
    ax.set_title("(b) Anti-Collapse Geometry $\\times$ Transport", fontweight="bold", fontsize=8.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.1, borderpad=0.25)

    fig.savefig(FIG_DIR / "fig2_triaxis_and_geometry.pdf")
    plt.close(fig)


def make_fig3():
    recs = load_json("v2b_sweeps_and_ablations.json")["records"]
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.32))
    fig.subplots_adjust(wspace=0.31)

    ax = axes[0]
    lams = [0.0, 0.25, 0.5, 0.75, 1.0]
    for meth, col_key, lbl, mk, ls, col in [
        ("Oracle", "Readout/joints", "Oracle", None, "--", COLORS["oracle"]),
        ("Ideal_RR", "Readout/joints", "Ideal RR", "^", ":", COLORS["ideal_rr"]),
        ("LeWM", "Readout/joints", "CWM", "s", "-", COLORS["cwm"]),
        ("MGT-Sparse", "Readout/joints", "HMI-JEPA", "o", "-", COLORS["hmi"]),
    ]:
        mus, sds = [], []
        for lam in lams:
            mu, sd = agg_records(recs, f"gain_{lam}", meth, col_key)
            mus.append(mu * 100)
            sds.append(sd * 100)
        mus, sds = np.array(mus), np.array(sds)
        ax.plot(lams, mus, label=lbl, color=col, marker=mk, markersize=3.7, linestyle=ls, lw=1.4)
        if meth in ("LeWM", "MGT-Sparse"):
            ax.fill_between(lams, mus - sds, mus + sds, color=col, alpha=0.13)
    ax.axhline(0, color="#aaaaaa", lw=0.7)
    ax.set_xlabel("Gain-fault fraction $\\lambda$")
    ax.set_ylabel("Pixel CF $R^2$ (%)")
    ax.set_title("(a) Multiplicative Gain Dial", fontweight="bold", fontsize=8.4)
    ax.set_xticks(lams)
    ax.set_ylim(-38, 108)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=5.8, handlelength=1.6, borderpad=0.25, labelspacing=0.20)

    ax = axes[1]
    Ls = [1.25, 2.5, 5.0, 10.0, 1000.0]
    for meth, col_key, lbl, mk, ls, col in [
        ("Oracle", "Readout/position", "Oracle", None, "--", COLORS["oracle"]),
        ("Ideal_RR", "Readout/position", "Ideal RR", "^", ":", COLORS["ideal_rr"]),
        ("LeWM", "Readout/position", "CWM", "s", "-", COLORS["cwm"]),
        ("Fork-JEPA", "Readout/position", "Fork-JEPA", "v", "-.", COLORS["fork"]),
        ("MGT-Sparse", "Readout/position", "HMI-JEPA", "o", "-", COLORS["hmi"]),
    ]:
        mus, sds = [], []
        for L in Ls:
            mu, sd = agg_records(recs, f"eddy_{L}", meth, col_key)
            mus.append(mu * 100)
            sds.append(sd * 100)
        mus, sds = np.array(mus), np.array(sds)
        ax.plot(Ls, mus, label=lbl, color=col, marker=mk, markersize=3.7, linestyle=ls, lw=1.4)
        if meth == "MGT-Sparse":
            ax.fill_between(Ls, mus - sds, mus + sds, color=col, alpha=0.13)
    ax.set_xscale("log")
    ax.set_xlabel("Eddy wavelength $L$")
    ax.set_ylabel("Pixel CF $R^2$ (%)")
    ax.set_title("(b) Spatial Current Gradient", fontweight="bold", fontsize=8.4)
    ax.set_ylim(38, 106)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=5.8, handlelength=1.6, borderpad=0.25, labelspacing=0.20)

    ax = axes[2]
    excs = [0.05, 0.15, 0.35, 1.0]
    xpos = np.arange(len(excs))
    for meth, col_key, lbl, mk, ls, col in [
        ("Oracle", "Readout/position", "Oracle", None, "--", COLORS["oracle"]),
        ("LeWM", "Readout/position", "CWM", "s", "-", COLORS["cwm"]),
        ("Fork-JEPA", "Readout/position", "Fork-JEPA", "^", "-.", COLORS["fork"]),
        ("MGT-Sparse", "Readout/position", "HMI-JEPA", "o", "-", COLORS["hmi"]),
    ]:
        mus, sds = [], []
        for e in excs:
            mu, sd = agg_records(recs, f"wall_{e}", meth, col_key)
            mus.append(mu * 100)
            sds.append(sd * 100)
        mus, sds = np.array(mus), np.array(sds)
        ax.plot(xpos, mus, label=lbl, color=col, marker=mk, markersize=3.7, linestyle=ls, lw=1.4)
        if meth in ("LeWM", "MGT-Sparse"):
            ax.fill_between(xpos, mus - sds, mus + sds, color=col, alpha=0.13)
    ax.set_xticks(xpos)
    ax.set_xticklabels([str(e) for e in excs])
    ax.set_xlabel("Policy excitation $\\eta_{\\text{policy}}$")
    ax.set_ylabel("Pixel CF $R^2$ (%)")
    ax.set_title("(c) Policy Excitation Boundary", fontweight="bold", fontsize=8.4)
    ax.set_ylim(18, 100)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=5.8, handlelength=1.6, borderpad=0.25, labelspacing=0.20)

    fig.savefig(FIG_DIR / "fig3_pixel_phase_boundaries.pdf")
    plt.close(fig)


def make_fig4():
    main_recs = load_json("v2b_main_pixel_suite.json")["records"]
    dist_recs = load_json("v2b_distractors.json")["records"]
    act_recs = load_json("v2b_active_and_scaling.json")["records"]

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.40))
    fig.subplots_adjust(wspace=0.31)

    ax = axes[0]
    models = [
        ("LeWM", "CWM"),
        ("LeWM+IDM", "A$^2$-JEPA"),
        ("Sparse-vanilla", "HMI\nVanilla"),
        ("Sparse-coord", "HMI\nCoord"),
        ("MGT-Sparse", "HMI-JEPA"),
    ]
    x = np.arange(len(models))
    w = 0.36
    push_r2 = [agg_records(main_recs, "push_contact", m, "pusher_r2")[0] * 100 for m, _ in models]
    cf_r2 = [agg_records(main_recs, "push_contact", m, "Feature/block_disp")[0] * 100 for m, _ in models]
    orc_disp, _ = agg_records(main_recs, "push_contact", "Oracle", "Readout/block_disp")
    ax.bar(x - w / 2, push_r2, width=w, color=COLORS["fork"], label="Pusher State $R^2$")
    ax.bar(x + w / 2, cf_r2, width=w, color=COLORS["hmi"], label="Block Disp. CF $R^2$")
    ax.axhline(orc_disp * 100, color=COLORS["oracle"], lw=1.0, ls="--", label="Oracle")
    ax.axhline(0, color="#888888", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models], fontsize=5.9)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(-8, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("(a) ContactPush Attribution", fontweight="bold", fontsize=8.4)
    ax.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=5.6, ncol=1, borderpad=0.22, labelspacing=0.16)

    ax = axes[1]
    envs = [("boat_smooth", "position", "DriftBoat"), ("reach_gain", "joints", "GainReach")]
    xd = np.arange(len(envs))
    wd = 0.24
    for j, (meth, lbl, col) in enumerate([
        ("Pixel-AE", "Pixel-AE", COLORS["ae"]),
        ("LeWM", "CWM", COLORS["cwm"]),
        ("MGT-Sparse", "HMI-JEPA", COLORS["hmi"]),
    ]):
        vals, errs = [], []
        for grp, view, _ in envs:
            metric = f"Readout/{view}" if meth == "MGT-Sparse" else f"Feature/{view}"
            mu, sd = agg_records(dist_recs, grp, meth, metric)
            vals.append(mu * 100)
            errs.append(sd * 100)
        ax.bar(xd + (j - 1.0) * wd, vals, width=wd, color=col, label=lbl, yerr=errs,
               error_kw=dict(ecolor="#222222", elinewidth=0.7, capsize=1.8))
    ax.axhline(0, color="#888888", lw=0.7)
    ax.set_xticks(xd)
    ax.set_xticklabels([e[2] for e in envs], fontsize=7.0)
    ax.set_ylabel("CF $R^2$ under Distractors (%)")
    ax.set_ylim(-54, 122)
    ax.set_yticks([-40, -20, 0, 20, 40, 60, 80, 100])
    ax.set_title("(b) Dynamic Visual Distractors", fontweight="bold", fontsize=8.4)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=5.8, borderpad=0.22, labelspacing=0.18)

    ax = axes[2]
    Ps = [0, 64, 128, 256, 512, 1024, 2048]
    xp = np.arange(len(Ps))
    g_mu, g_sd = [], []
    for P in Ps:
        m = "P=0" if P == 0 else f"random P={P}"
        mu, sd = agg_records(act_recs, "reach_gain", m, "Readout/joints")
        g_mu.append(mu * 100)
        g_sd.append(sd * 100)
    g_mu, g_sd = np.array(g_mu), np.array(g_sd)
    ax.plot(xp, g_mu, color=COLORS["hmi"], marker="o", markersize=3.6, lw=1.4, label="GainReach")
    ax.fill_between(xp, g_mu - g_sd, g_mu + g_sd, color=COLORS["hmi"], alpha=0.13)

    p_mu, p_sd = [], []
    for P in Ps:
        m = "P=0" if P == 0 else f"random P={P}"
        mu, sd = agg_records(act_recs, "push_contact", m, "Feature/block_disp")
        p_mu.append(mu * 100)
        p_sd.append(sd * 100)
    p_mu, p_sd = np.array(p_mu), np.array(p_sd)
    ax.plot(xp, p_mu, color=COLORS["hmi0"], marker="s", markersize=3.6, lw=1.4, label="ContactPush")
    ax.fill_between(xp, p_mu - p_sd, p_mu + p_sd, color=COLORS["hmi0"], alpha=0.13)

    Ps_act = [64, 128, 256, 512, 1024]
    xa = np.arange(1, 6)
    pa_mu = [agg_records(act_recs, "push_contact", f"active P={P}", "Feature/block_disp")[0] * 100 for P in Ps_act]
    ax.plot(xa, pa_mu, color="#d95f02", marker="^", markersize=3.6, lw=1.2, ls="--", label="Push (Active $\\hat{L}_{\\mathrm{var}}$)")

    ax.axhline(orc_disp * 100, color=COLORS["hmi0"], lw=0.8, ls=":", alpha=0.8)
    ax.axhline(49.6, color=COLORS["hmi"], lw=0.8, ls=":", alpha=0.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(["0", "64", "128", "256", "512", "1k", "2k"], fontsize=6.4)
    ax.set_xlabel("Coupled fork budget $P$")
    ax.set_ylabel("Pixel CF $R^2$ (%)")
    ax.set_ylim(-38, 98)
    ax.set_title("(c) Fork Scaling & Active Query", fontweight="bold", fontsize=8.4)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=5.6, borderpad=0.24, labelspacing=0.18)

    fig.savefig(FIG_DIR / "fig4_contact_distractors_scaling.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: V7 Unified 3x2D + 3x3D Closed-Loop Control & Latency Frontier
# ---------------------------------------------------------------------------


def make_fig5():
    rows = load_v7_jsonl()
    ctrl_rows = [r for r in rows if r["meta"]["group"] == "control"]

    regime_keys = [
        ("gain_reach", "GainReach\n(2D)"),
        ("contact_push", "ContactPush\n(2D)"),
        ("wall_bounce", "WallBounce\n(2D)"),
        ("cube_push", "Cube-Push\n(3D UR5e)"),
        ("scene_drawer", "Scene-Drawer\n(3D UR5e)"),
        ("scene_button", "Scene-Button\n(3D UR5e)"),
    ]

    arm_specs = [
        ("LeWM", "LeWM", COLORS["lewm"], "o"),
        ("CWM", "CWM", COLORS["cwm"], "s"),
        ("Fork-JEPA", "Fork-JEPA", COLORS["fork"], "D"),
        ("A2-JEPA", "A$^2$-JEPA", COLORS["a2jepa"], "v"),
        ("INTACT", "INTACT", COLORS["intact"], "^"),
        ("HMI-JEPA", "HMI-JEPA (Ours)", COLORS["hmi"], "*"),
    ]

    def stats(label: str, regime: str, key: str):
        vals = [r["metrics"][key] for r in ctrl_rows if r["meta"]["label"] == label and r["regime"] == regime]
        assert len(vals) == 3, f"Expected 3 seeds for ({label}, {regime}, {key}), got {len(vals)}"
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.52), gridspec_kw={"width_ratios": [1.88, 1.0]})
    fig.subplots_adjust(wspace=0.25)

    x = np.arange(len(regime_keys))
    w = 0.132
    offsets = (np.arange(len(arm_specs)) - (len(arm_specs) - 1) / 2.0) * w

    for j, (raw_lbl, disp_lbl, col, _) in enumerate(arm_specs):
        mus, sds = [], []
        for rk, _ in regime_keys:
            mu, sd = stats(raw_lbl, rk, "success_pct")
            mus.append(mu)
            sds.append(sd)
        ax1.bar(
            x + offsets[j], mus, width=w, color=col, label=disp_lbl,
            yerr=sds, error_kw=dict(ecolor="#222222", elinewidth=0.55, capsize=1.2)
        )

    ax1.axvline(2.5, color="#888888", lw=0.9, ls="--")
    ax1.text(1.0, 106, "2D CF-LeapBench", ha="center", va="center", fontsize=6.5, color="#444444", fontweight="bold")
    ax1.text(4.0, 106, "3D MuJoCo UR5e (OGBench)", ha="center", va="center", fontsize=6.5, color="#143f7a", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([rk[1] for rk in regime_keys], fontsize=6.1)
    ax1.set_ylabel("4-Step Goal-Image SR (%)")
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title("(a) Unified 3$\\times$2D + 3$\\times$3D Closed-Loop Control (3 seeds)", fontweight="bold", fontsize=8.1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=True, framealpha=0.94,
               fontsize=5.5, columnspacing=0.75, borderpad=0.22)

    # Panel (b): 6-Task Macro SR vs. B1 Latency (Graph for 0-cand deterministic, Eager for CEM)
    offsets_text = {
        "LeWM": (-0.45, -5.2),
        "CWM": (0.14, 1.5),
        "Fork-JEPA": (-0.65, -5.0),
        "A2-JEPA": (-0.82, 2.2),
        "INTACT": (0.14, -1.8),
        "HMI-JEPA": (0.18, -1.5),
    }

    for raw_lbl, disp_lbl, col, mk in arm_specs:
        sr_all = [stats(raw_lbl, rk, "success_pct")[0] for rk, _ in regime_keys]
        sr1_all = [stats(raw_lbl, rk, "first_step_pct")[0] for rk, _ in regime_keys]
        lat_key = "graph_b1_latency_ms" if raw_lbl in ("INTACT", "HMI-JEPA") else "b1_latency_ms"
        ms_all = [stats(raw_lbl, rk, lat_key)[0] for rk, _ in regime_keys]
        macro_sr = float(np.mean(sr_all))
        macro_sr1 = float(np.mean(sr1_all))
        macro_ms = float(np.mean(ms_all))
        sz = 105 if mk == "*" else 40
        ax2.scatter([macro_ms], [macro_sr], color=col, marker=mk, s=sz, zorder=4, edgecolors="#111111", linewidths=0.55)
        dx, dy = offsets_text[raw_lbl]
        txt = f"HMI-JEPA\n(Step-1: {macro_sr1:.1f}%)" if raw_lbl == "HMI-JEPA" else disp_lbl
        ax2.annotate(
            txt, (macro_ms, macro_sr), xytext=(macro_ms + dx, macro_sr + dy),
            fontsize=5.6, color="#143f7a" if mk == "*" else "#222222",
            fontweight="bold" if mk == "*" else "normal"
        )

    # Add CWM+INTACT zero-candidate ablation point (open circle) for fair 0-cand reference
    cwm_i_sr = float(np.mean([stats("cwm_intact_direct", rk, "success_pct")[0] for rk, _ in regime_keys]))
    cwm_i_ms = float(np.mean([stats("cwm_intact_direct", rk, "graph_b1_latency_ms")[0] for rk, _ in regime_keys]))
    ax2.scatter([cwm_i_ms], [cwm_i_sr], facecolor="white", edgecolor=COLORS["cwm"], marker="o", s=34, linewidths=1.1, zorder=3)
    ax2.annotate("CWM+INTACT\n(0 cand.)", (cwm_i_ms, cwm_i_sr), xytext=(cwm_i_ms + 0.16, cwm_i_sr - 3.0),
                 fontsize=5.2, color="#b04a00")

    ax2.set_xlabel("Single-Step B1 Latency (ms $\\downarrow$)")
    ax2.set_ylabel("6-Task Macro 4-Step SR (% $\\uparrow$)")
    ax2.set_xlim(0.15, 4.15)
    ax2.set_ylim(47, 92)
    ax2.set_title("(b) 6-Task Accuracy vs. Latency", fontweight="bold", fontsize=8.1)

    fig.savefig(FIG_DIR / "fig5_visual_hindsight_planning.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Frozen DINOv3 Causal Heatmap (Collaborator V6 Showstopper)
# Figure 7: Qualitative 3D Workstation Replays (Appendix C)
# ---------------------------------------------------------------------------


def make_fig6_and_fig7():
    src_dino = COLLAB_DOCS / "dinov3_causal_heatmaps.png"
    dst_dino = FIG_DIR / "fig6_dinov3_causal_heatmaps.png"
    if src_dino.exists():
        shutil.copy2(src_dino, dst_dino)
    else:
        assert dst_dino.exists(), f"Missing DINOv3 causal heatmap at {src_dino} and {dst_dino}"

    drawer = Image.open(VIS_DIR / "06_ogbench_scene_drawer.png").convert("RGB")
    button = Image.open(VIS_DIR / "07_ogbench_scene_button.png").convert("RGB")
    w, h = drawer.size
    d_band = drawer.crop((0, h // 2, w, h))
    b_band = button.crop((0, h // 2, w, h))
    gap = 28
    canvas = Image.new("RGB", (w * 2 + gap, h // 2), (255, 255, 255))
    canvas.paste(d_band, (0, 0))
    canvas.paste(b_band, (w + gap, 0))
    canvas.save(FIG_DIR / "fig7_3d_mujoco_qualitative.png")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6_and_fig7()
    print("Generated all V5.0 Unified HMI-JEPA figures in", FIG_DIR)


if __name__ == "__main__":
    main()
