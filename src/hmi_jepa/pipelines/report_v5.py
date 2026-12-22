"""Matched-seed statistics and deterministic publication from the JSONL ledger."""

from collections import defaultdict
from dataclasses import replace
import math
import statistics

from scipy.stats import t
import yaml

from .report_v4 import LABELS as V4_LABELS, NAMES as V4_NAMES

NAMES = {"macro": "Macro", **V4_NAMES}
LABELS = {
    **V4_LABELS,
    "hmi_moe_v5": "V5 Cross-channel",
    "subspace_belief_v5": "V5 Precision",
    "belief_forks_only": "V5 Forks only",
    "d_optimal_active": "V5 D-optimal",
    "contrastive_pseudo_fork": "V5 Contrastive",
    "geometry_smooth": "V5 Smooth",
    "geometry_masked": "V5 Smooth + mask",
}
PRIMARY = {"prediction": "cf_r2", "control": "success_pct", "scaling": "cf_r2"}
REFERENCES = {"prediction": "rigid_cwm", "control": "hmi_intact_direct", "scaling": "random"}
PAIRS = {
    "hmi_moe_v5": ["hmi_moe", "hmi_0_denoised"],
    "subspace_belief_v5": ["hmi_intact_subspace", "belief_hmi_intact_direct", "belief_forks_only"],
    "belief_forks_only": ["hmi_intact_subspace"],
    "geometry_smooth": ["geometry_bounded", "geometry_moe"],
    "geometry_masked": ["geometry_smooth"],
    "contrastive_pseudo_fork": ["pseudo_fork", "random"],
    "d_optimal_active": ["random", "ensemble"],
}


def verify(rows, cfg):
    if not rows or len({r.run_id for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate ledger IDs")
    expected = set()
    for regime, spec in cfg["regimes"].items():
        for seed in cfg["seeds"]:
            labels = set(cfg["transports"]) | {"geometry_moe", "geometry_smooth", "geometry_bounded"}
            if regime in cfg["mask"]["regimes"]:
                labels.add("geometry_masked")
            expected.update((regime, seed, "prediction", label, 0) for label in labels)
            expected.update(
                (regime, seed, "control", label, 0)
                for label in [*cfg["controllers"], "hmi_intact_direct_feat", "belief_forks_only"]
            )
            expected.update(
                (regime, seed, "scaling", label, b)
                for label in cfg["samplers"]
                for b in cfg["eval"]["budgets"]
            )
    plans = {}
    for r in rows:
        m = r.meta
        group, label = m["group"], m["label"]
        key = (r.regime, r.seed, group, label, m["budget"] if group == "scaling" else 0)
        if key not in expected or not all(math.isfinite(v) for v in r.metrics.values()):
            raise ValueError(f"Unexpected, duplicate or non-finite row {key}")
        expected.remove(key)
        if m["test_parents"] != cfg["data"]["test"] or (
            r.regime.startswith("cube_") and m["backend"] != "mujoco"
        ):
            raise ValueError("Cohort or simulator mismatch")
        if group == "scaling":
            if m["resets"] != (0 if label.endswith("pseudo_fork") else m["budget"]):
                raise ValueError("Reset accounting mismatch")
        elif min(r.metrics[f"b{b}_{metric}_ms"] for b in (1, 64) for metric in ("latency", "p95")) <= 0:
            raise ValueError("Nonpositive latency")
        if group == "control":
            episodes = r.metrics["episodes"]
            if not episodes or plans.setdefault(key[:2], episodes) != episodes:
                raise ValueError("Mismatched planning cohorts")
            if r.controller == "subspace_belief_v5" and r.readout_mode != "feat":
                raise ValueError("Privileged belief inputs")
            if not 0 <= r.metrics["success_pct"] <= 100 or any(
                f"error_t{i + 1}" not in r.metrics for i in range(m["horizon"])
            ):
                raise ValueError("Incomplete control evaluation")
        if "hit_to_no_n" in r.metrics:
            if sum(v for k, v in r.metrics.items() if k.endswith("_n")) != m["test_parents"]:
                raise ValueError("Missing quadrant")
    if expected:
        raise ValueError(f"Missing {len(expected)} results including {next(iter(expected))}")


def paired(values, base, higher=True):
    if len(values) != len(base) or len(values) < 2:
        raise ValueError("Paired samples required")
    diff = [x - y for x, y in zip(values, base)]
    delta = statistics.mean(diff)
    sd = statistics.stdev(diff)
    margin = float(t.ppf(0.975, len(diff) - 1)) * sd / math.sqrt(len(diff))
    return dict(
        mean=statistics.mean(values),
        std=statistics.stdev(values),
        delta=delta,
        delta_std=sd,
        lo=delta - margin,
        hi=delta + margin,
        wins=sum(d > 0 if higher else d < 0 for d in diff),
    )


def aggregate(rows, cfg):
    """Cross regimes within seed first. No pseudo-replication of frames or episodes."""
    verify(rows, cfg)
    grouped = defaultdict(dict)
    macros = defaultdict(list)
    for r in rows:
        group, label = r.meta["group"], r.meta["label"]
        arm = (group, label, r.meta["budget"] if group == "scaling" else 0)
        grouped[(r.regime, *arm)][r.seed] = r
        macros[(*arm, r.seed)].append(r)
    for (group, label, budget, seed), batch in macros.items():
        if len(batch) != len(cfg["regimes"]):
            continue
        keys = set.intersection(*(set(r.metrics) for r in batch))
        metrics = {
            k: statistics.mean(r.metrics[k] for r in batch)
            for k in keys
            if not k.startswith("error_t") and k != "final_error" and "_to_" not in k
        }
        grouped["macro", group, label, budget][seed] = replace(
            batch[0], regime="macro", env_name="macro", metrics=metrics
        )
    seeds = cfg["seeds"]
    for (regime, group, label, budget), batch in grouped.items():
        raw = batch[seeds[0]]
        refs = PAIRS.get(label, [REFERENCES[group]])
        for j, ref in enumerate(refs):
            reference = grouped[regime, group, ref, budget]
            metrics = {}
            keys = set.intersection(*(set(r.metrics) for r in batch.values()))
            for key in sorted(keys):
                values = [batch[s].metrics[key] for s in seeds]
                if all(key in reference[s].metrics for s in seeds):
                    higher = key.endswith(("cf_r2", "pct", "action_contrast"))
                    stats = paired(values, [reference[s].metrics[key] for s in seeds], higher)
                else:
                    stats = dict(mean=statistics.mean(values), std=statistics.stdev(values))
                metrics.update({key + "_" + k: v for k, v in stats.items()})
            yield replace(
                raw,
                run_id=f"summary-{regime}-{group}-{label}-{budget}-vs-{ref}",
                seed=-1,
                metrics=metrics,
                meta=dict(
                    group="aggregate",
                    source_group=group,
                    label=label,
                    reference=ref,
                    primary=j == 0,
                    seeds=seeds,
                    budget=raw.meta["budget"],
                ),
            )


def format_stat(row, key):
    m = row.metrics
    if key + "_mean" not in m:
        return "—"
    return f"{m[key + '_mean']:.3f} ± {m[key + '_std']:.3f}"


def format_delta(row, key):
    m = row.metrics
    if key + "_delta" not in m or row.meta["label"] == row.meta["reference"]:
        return ["—", "—", "—"]
    return [
        f"{m[key + '_delta']:+.3f}",
        f"[{m[key + '_lo']:+.3f}, {m[key + '_hi']:+.3f}]",
        f"{m[key + '_wins']}/3",
    ]


def export(rows, out, cfg):
    raw = [r for r in rows if r.meta["group"] != "aggregate"]
    agg = [r for r in rows if r.meta["group"] == "aggregate"]
    first = raw[0].meta
    latency = [r for r in raw if "b1_latency_ms" in r.metrics]
    failures = [r for r in latency if r.metrics["b1_latency_ms"] >= 1 or r.metrics["b1_p95_ms"] >= 2]
    mode = "CUDA graph replay" if first["cuda_graph"] else ("compiled" if first["compiled"] else "eager")
    md = [
        "# HMI-JEPA V5 | Paired visual benchmark",
        "",
        f"Seeds {cfg['seeds']} · {first['gpu']} · PyTorch {first['torch']} · {len(raw)} individual results.",
        "",
        "Reported averages use mean ± sample SD across three seeds. A macro value averages regimes within each seed first. "
        "Δ is method minus the named reference. Intervals are two-sided paired 95% Student t intervals (2 df). "
        "Wins count strictly better seeds. With three seeds the intervals are exploratory and unadjusted for multiple comparisons.",
        "",
        f"Each seed and regime uses {first['factual']} factual samples, {cfg['data']['forks']} training and validation forks "
        f"and {first['test_parents']} held-out parents. Both cube regimes require OGBench MuJoCo. "
        "CF R² scores physical displacement in percent. Readout heads use an inner 15% fold for selection and mixture shrinkage. "
        "All scaling arms use the same V4 mixture, initialization and fixed schedule at each budget, without validation. "
        f"Exact acquisitions charge the shared initial {cfg['eval']['warm_start']} labels. Pseudo-pairs use zero resets within persistent episodes.",
        "",
        f"Success is entry into tolerance at least once in {first['horizon']} commands on initially unsolved goals. "
        "Step error is instantaneous, including after first success. Normalized error divides distance by each regime's success tolerance. "
        "Both V5 controllers reuse the frozen M4 feature actor. Precision also uses "
        f"{cfg['data']['episodes'] * cfg['data']['persistence']} logged RGB/action transitions per cohort. Forks only omits that history. "
        f"No state probe supplies either controller. The {cfg['mask']['fraction']:.0%} mask ablation is restricted to contact regimes. "
        "Bounded and raw unwarp share one trained encoder. The smooth variant is trained end to end. "
        "The masked and unmasked smooth variants share their initial backbone and minibatch order.",
        "",
        f"Timings use {mode} with resident RGB, including encoding, excluding host transfer, simulation and rendering. "
        f"Each batch uses 24 warmups and {first['latency_iters']} synchronized samples. B64 is milliseconds per batch. "
        f"{len(latency) - len(failures)}/{len(latency)} individual measurements met both B1 limits (mean < 1 ms, p95 < 2 ms). "
        f"The largest B1 mean was {max(r.metrics['b1_latency_ms'] for r in latency):.4f} ms. "
        f"The largest B1 p95 was {max(r.metrics['b1_p95_ms'] for r in latency):.4f} ms.",
        "",
    ]
    tex = [
        r"% Requires graphicx. Each table is scaled to the current line width.",
        r"% Three paired seeds. Mean +/- sample SD, two-sided paired 95 percent t intervals (df 2).",
    ]

    def escape(s):
        return (
            str(s)
            .replace("%", r"\%")
            .replace("_", r"\_")
            .replace("±", r"$\pm$")
            .replace("²", r"$^2$")
            .replace("Δ", r"$\Delta$")
            .replace("→", r"$\to$")
            .replace("—", "--")
        )

    def table(title, headers, body):
        if not body:
            return
        md.extend(["## " + title, "", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
        tex.extend(
            [
                r"\begin{table}[htbp]\centering",
                r"\caption{" + escape(title) + "}",
                r"\resizebox{\linewidth}{!}{\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
                r"\hline",
                " & ".join(map(escape, headers)) + r" \\ \hline",
            ]
        )
        for cells in body:
            md.append("| " + " | ".join(map(str, cells)) + " |")
            tex.append(" & ".join(map(escape, cells)) + r" \\")
        md.append("")
        tex.extend([r"\hline\end{tabular}}", r"\end{table}", ""])

    def title(r):
        return LABELS[r.meta["label"]]

    def result(r, key):
        return [title(r), format_stat(r, key), LABELS[r.meta["reference"]], *format_delta(r, key)]

    for regime in ["macro", *cfg["regimes"]]:
        if regime != "macro":
            tex.append(r"\clearpage")
        cohort = [r for r in agg if r.regime == regime]
        for group, key in PRIMARY.items():
            subset = [r for r in cohort if r.meta["source_group"] == group]
            body = [([r.meta["budget"]] if group == "scaling" else []) + result(r, key) for r in subset]
            table(
                NAMES[regime] + " / " + group,
                (["Pairs"] if group == "scaling" else [])
                + [
                    "Method",
                    "SR %" if group == "control" else "CF R² %",
                    "Reference",
                    "Δ pp",
                    "95% CI",
                    "Wins",
                ],
                body,
            )
        main = [r for r in cohort if r.meta["primary"] and r.meta["source_group"] != "scaling"]
        table(
            NAMES[regime] + " / RGB latency (ms)",
            ["Method", "B1 mean", "B1 p95", "B64 mean", "B64 p95"],
            [
                [title(r)]
                + [format_stat(r, k) for k in ("b1_latency_ms", "b1_p95_ms", "b64_latency_ms", "b64_p95_ms")]
                for r in main
            ],
        )
        table(
            NAMES[regime] + " / control error in tolerance units",
            ["Method", "First SR %"] + [f"Step {i + 1}" for i in range(first["horizon"])],
            [
                [title(r), format_stat(r, "first_step_pct")]
                + [format_stat(r, f"normalized_t{i + 1}") for i in range(first["horizon"])]
                for r in main
                if r.meta["source_group"] == "control"
            ],
        )
        table(
            NAMES[regime] + " / pseudo-pair diagnostics",
            ["Pairs", "Method", "Action L2 gap", "Parent feature RMS gap"],
            [
                [r.meta["budget"], title(r), format_stat(r, "action_contrast"), format_stat(r, "state_gap")]
                for r in cohort
                if r.meta["primary"] and r.meta["label"].endswith("pseudo_fork")
            ],
        )
        if regime in ("cube_contact", "contact_push", "cube_gain"):
            suffix = "_mm" if regime.startswith("cube_") else ""
            keys = [s + "_rmse" + suffix for s in ("no_to_no", "hit_to_no", "no_to_hit", "hit_to_hit")]
            table(
                NAMES[regime] + " / contact RMSE (" + ("mm" if suffix else "scene units") + ")",
                ["Method", "No → No", "Hit → No", "No → Hit", "Hit → Hit"],
                [
                    [title(r)] + [format_stat(r, k) for k in keys]
                    for r in main
                    if r.meta["source_group"] == "prediction"
                ],
            )
            table(
                NAMES[regime] + " / paired contact error (" + ("mm" if suffix else "scene units") + ")",
                ["Quadrant", "Method", "RMSE", "Reference", "Δ", "95% CI", "Wins"],
                [
                    [q] + result(r, k)
                    for r in cohort
                    if r.meta["label"] == "hmi_moe_v5"
                    for q, k in zip(["Hit → No", "No → Hit"], keys[1:3])
                    if k + "_mean" in r.metrics
                ],
            )
    table(
        "V5 cross-channel contribution / inference ablation",
        ["Regime", "CF R² %", "Cross disabled %", "Diagonal α", "Cross α", "Nonlinear α"],
        [
            [NAMES[r.regime]]
            + [
                format_stat(r, k)
                for k in ("cf_r2", "without_cross_cf_r2", "alpha_diag", "alpha_cross", "alpha_nonlinear")
            ]
            for r in agg
            if r.meta["primary"] and r.meta["label"] == "hmi_moe_v5"
        ],
    )
    table(
        "B1 threshold misses",
        ["Regime", "Seed", "Method", "Mean ms", "p95 ms"],
        [
            [
                NAMES[r.regime],
                r.seed,
                title(r),
                f"{r.metrics['b1_latency_ms']:.4f}",
                f"{r.metrics['b1_p95_ms']:.4f}",
            ]
            for r in failures
        ],
    )
    (out / "summary.md").write_text("\n".join(md))
    (out / "tables.tex").write_text("\n".join(tex).replace("α", r"$\alpha$"))


def publish(cfg, store, out):
    for row in aggregate(store.load_all(), cfg):
        store.append(row)
    export(store.load_all(), out, cfg)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    store.path.replace(out / "metrics.jsonl")
