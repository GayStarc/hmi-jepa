"""Consistency checks and table exports driven only by the benchmark ledger."""

import math
from statistics import fmean

LABELS = {
    "rigid_cwm": "Rigid CWM",
    "hmi_0": "HMI-0",
    "hmi_sparse": "HMI-Sparse",
    "hmi_0_denoised": "M1 Denoised",
    "hmi_moe": "M2 Mixture",
    "geometry_moe": "M6 Unwarped + mixture",
    "geometry_bounded": "M6 Bounded + mixture",
    "intact_direct": "INTACT-Direct",
    "cwm_intact_direct": "CWM + INTACT",
    "hmi_intact_direct": "HMI + INTACT (Rd.)",
    "hmi_intact_direct_feat": "HMI + INTACT (Feat.)",
    "hmi_intact_subspace": "M4 Subspace (Feat.)",
    "belief_hmi_intact_direct": "M5 Belief (Rd.)",
    "random": "Random exact",
    "ensemble": "M5 Active exact",
    "pseudo_fork": "M3 Zero-reset",
}
NAMES = {
    "drift_boat": "DriftBoat",
    "gain_reach": "GainReach",
    "contact_push": "ContactPush",
    "cube_contact": "Cube-Contact",
    "cube_gain": "Cube-Gain",
}


def verify(rows):
    if not rows or len({r.run_id for r in rows}) != len(rows):
        raise ValueError("Empty benchmark or duplicate run ID")
    seen = set()
    for r in rows:
        key = r.regime, r.meta["group"], r.meta["label"], r.meta["budget"]
        if key in seen or not all(math.isfinite(v) for v in r.metrics.values()):
            raise ValueError(f"Duplicate or nonfinite result {key}")
        seen.add(key)
        if r.meta["group"] != "scaling":
            for b in (1, 64):
                if min(r.metrics[f"b{b}_latency_ms"], r.metrics[f"b{b}_p95_ms"]) <= 0:
                    raise ValueError("Invalid latency")
        if r.meta["group"] == "control" and not 0 <= r.metrics["success_pct"] <= 100:
            raise ValueError("Invalid SR")
        if "hit_to_no_n" in r.metrics:
            if sum(v for k, v in r.metrics.items() if k.endswith("_n")) != r.meta["test_parents"]:
                raise ValueError("Inconsistent quadrant counts")
    expected = {
        "prediction": {
            "rigid_cwm",
            "hmi_0",
            "hmi_sparse",
            "hmi_0_denoised",
            "hmi_moe",
            "geometry_moe",
            "geometry_bounded",
        },
        "control": {
            "intact_direct",
            "cwm_intact_direct",
            "hmi_intact_direct",
            "hmi_intact_direct_feat",
            "hmi_intact_subspace",
            "belief_hmi_intact_direct",
        },
    }
    budgets = {r.meta["budget"] for r in rows if r.meta["group"] == "scaling"}
    if not budgets:
        raise ValueError("Missing scaling experiment")
    for regime in {r.regime for r in rows}:
        cohort = [r for r in rows if r.regime == regime]
        for group, required in expected.items():
            labels = [r.meta["label"] for r in cohort if r.meta["group"] == group]
            if len(labels) != len(set(labels)) or not required.issubset(labels):
                raise ValueError(f"Missing or repeated {group} arm for {regime}")
        if len({(r.meta["backend"], r.seed, r.meta["test_parents"]) for r in cohort}) != 1:
            raise ValueError("Mixed evaluation cohorts")
        if len({r.metrics["episodes"] for r in cohort if r.meta["group"] == "control"}) != 1:
            raise ValueError("Unmatched planning cohorts")
        for budget in budgets:
            if {
                r.meta["label"] for r in cohort if r.meta["group"] == "scaling" and r.meta["budget"] == budget
            } != {"random", "ensemble", "pseudo_fork"}:
                raise ValueError("Missing acquisition arm")


def export_summary(store, out):
    rows = store.load_all()
    verify(rows)
    ref = rows[0]
    md = [
        "# HMI-JEPA V4 | Paired visual benchmark",
        "",
        f"Seed {ref.seed} · {ref.meta['gpu']} · PyTorch {ref.meta['torch']} · {ref.meta['factual']} factual samples · "
        f"{ref.meta['test_parents']} test parents per regime.",
        "",
        "CF R² scores displacement of the boat, joints, block, cube and gripper respectively. "
        "The probe is fitted on frozen factual features. Hit → No uses physical Euclidean RMSE. "
        "B1 and B64 are mean milliseconds per whole RGB batch, including encoding. "
        "All budgets count pairs, including validation or warm-start pairs. "
        "The main readout heads use internal validation displacement for checkpoint selection. "
        "M2 also shrinks its learned correction toward M1 on this fold. Budget sweeps use fixed steps without validation.",
        "",
        f"Success means reaching the target within {ref.meta['horizon']} commands under a persistent disturbance. "
        "Only goals initially outside tolerance are eligible. All policies share the same cases. "
        "The first command retries the factual event. Subsequent commands continue from the latest frame.",
        "",
    ]
    tex = [
        r"% Include with \input{summary.tex}. Each table is a separate float.",
        r"% B1 and B64 report mean milliseconds per RGB batch.",
    ]

    def table(title, header, body):
        md.extend(
            [
                f"## {title}",
                "",
                "| " + " | ".join(header) + " |",
                "| " + " | ".join(["---", "---"] + ["---:"] * (len(header) - 2)) + " |",
            ]
        )
        for row in body:
            md.append("| " + " | ".join(row) + " |")
        # Bound the height of each float, including the 60-row scaling study.
        chunk = (
            24
            if title == "Acquisition and pseudo-forks"
            else 21
            if title == "Counterfactual prediction"
            else 18
        )
        for start in range(0, len(body), chunk):
            part = start // chunk + 1
            caption = title + (f" (part {part})" if len(body) > chunk else "")
            tex.extend(
                [
                    r"\begin{table*}[htbp]",
                    r"\centering\scriptsize",
                    r"\setlength{\tabcolsep}{3pt}",
                    r"\caption{" + caption.replace("%", r"\%").replace("²", r"$^2$") + "}",
                    r"\label{tab:hmi-"
                    + title.split("(")[0].strip().lower().replace(" ", "-")
                    + "-"
                    + str(part)
                    + "}",
                    r"\begin{tabular}{ll" + "r" * (len(header) - 2) + "}",
                    r"\hline",
                ]
            )
            for row in [header, *body[start : start + chunk]]:
                cells = " & ".join(row).replace("%", r"\%").replace("→", r"$\to$").replace("²", r"$^2$")
                tex.append(cells.replace("_", r"\_") + " " + r"\\")
                if row is header:
                    tex.append(r"\hline")
            tex.extend([r"\hline", r"\end{tabular}", r"\end{table*}", ""])
        md.append("")

    def value(r, key):
        return f"{r.metrics[key]:.3f}" if key in r.metrics else "--"

    def macro(group, label, key, budget=None):
        cohort = [
            r.metrics[key]
            for r in rows
            if r.meta["group"] == group
            and r.meta["label"] == label
            and (budget is None or r.meta["budget"] == budget)
        ]
        if len(cohort) != len({r.regime for r in rows}):
            raise ValueError(f"Incomplete macro comparison for {label}")
        return f"{fmean(cohort):.3f}"

    md.append("Macro scores weight each regime equally. B1 and B64 are batch means in milliseconds.")
    md.append("")
    for group, title, field, unit in [
        ("prediction", "Mean prediction across regimes", "cf_r2", "CF R² %"),
        ("control", "Mean control across regimes", "success_pct", "SR %"),
    ]:
        labels = dict.fromkeys(r.meta["label"] for r in rows if r.meta["group"] == group)
        table(
            title,
            ["Method", unit, "B1", "B64"],
            [
                [LABELS[label]]
                + [macro(group, label, key) for key in (field, "b1_latency_ms", "b64_latency_ms")]
                for label in labels
            ],
        )
    budgets = sorted({r.meta["budget"] for r in rows if r.meta["group"] == "scaling"})
    table(
        "Fork budgets across regimes (CF R² %)",
        ["P", "Random exact", "Active exact", "Zero-reset"],
        [
            [str(budget)]
            + [macro("scaling", label, "cf_r2", budget) for label in ("random", "ensemble", "pseudo_fork")]
            for budget in budgets
        ],
    )

    for group, title, extra, keys in [
        (
            "prediction",
            "Counterfactual prediction",
            ["P", "CF R² %", "Hit → No mm", "B1", "B64"],
            ["cf_r2", "hit_to_no_rmse_mm", "b1_latency_ms", "b64_latency_ms"],
        ),
        (
            "control",
            "Image-goal control",
            ["P", "N", "SR %", "Step 1 %", "B1", "B64"],
            ["episodes", "success_pct", "first_step_pct", "b1_latency_ms", "b64_latency_ms"],
        ),
        ("scaling", "Acquisition and pseudo-forks", ["P", "CF R² %"], ["cf_r2"]),
    ]:
        body = []
        for r in rows:
            if r.meta["group"] != group:
                continue
            body.append(
                [
                    NAMES.get(r.regime, r.regime),
                    LABELS.get(r.meta["label"], r.meta["label"]),
                    str(r.meta["budget"]),
                ]
                + [str(r.metrics[k]) if k == "episodes" else value(r, k) for k in keys]
            )
        table(title, ["Regime", "Method"] + extra, body)
    md.extend(["## Evaluation settings", ""])
    for name in dict.fromkeys(r.regime for r in rows):
        r = next(r for r in rows if r.regime == name)
        md.append(
            f"- {NAMES.get(name, name)} · {r.meta['backend']} · tolerance {r.meta['tolerance']} in simulator units"
        )
    md.extend(
        [
            "",
            "These are single-seed comparisons. The low-quantile variance floor is a proxy. "
            "The active policy sees only warm-start outcomes when ranking the offline pool. "
            "Pseudo-forks use fixed-disturbance logs with no branch restores.",
            "",
        ]
    )
    (out / "summary.md").write_text("\n".join(md))
    (out / "summary.tex").write_text("\n".join(tex))
