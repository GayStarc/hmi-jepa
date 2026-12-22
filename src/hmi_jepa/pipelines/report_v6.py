"""V6 full-cohort verification, paired statistics and publication."""

from collections import defaultdict
from dataclasses import replace
import math
from statistics import mean, stdev

import yaml

from .report_v5 import paired, format_stat, format_delta, NAMES

V6 = "unified_hmi_v6"
V5 = "subspace_belief_v5"
M4 = "hmi_intact_subspace"
RD = "hmi_intact_direct"
DIRECT = "intact_direct"
CWM = "cwm_intact_direct"
RIGID = "rigid_cwm"
DEN = "hmi_0_denoised"
MOE = "hmi_moe_v5"
LABELS = {
    V6: "V6 Unified",
    V5: "V5 Precision",
    M4: "V4 Subspace",
    RD: "V3 HMI (Rd.)",
    DIRECT: "INTACT",
    CWM: "CWM + INTACT",
    RIGID: "Rigid CWM",
    "hmi_0": "HMI-0",
    "hmi_sparse": "HMI-Sparse",
    DEN: "Denoised spatial",
    MOE: "V5 Mixture",
    "pseudo_32": "Nearest P=32",
    "pseudo_64": "Nearest P=64",
}
CONTROL = [DIRECT, CWM, RD, M4, V5, V6]
PREDICTION = [RIGID, "hmi_0", "hmi_sparse", DEN, MOE, "pseudo_32", "pseudo_64"]


def verify(raw, cfg):
    if not raw or len(set(r.run_id for r in raw)) != len(raw):
        raise ValueError("Missing or duplicate record IDs")
    expected = set()
    cubes = cfg["foundation"]["regimes"]
    for family, regimes in [("compact", cfg["regimes"]), ("dino", cubes)]:
        for name in regimes:
            for seed in cfg["seeds"]:
                expected.update((family, name, seed, "control", k) for k in CONTROL)
                if name in cubes:
                    expected.update((family, name, seed, "prediction", k) for k in PREDICTION)
    expected.update(("dino", "cube_contact", 0, "example", k) for k in ("hit_to_no", "hit_to_hit"))
    anchors = {}
    hashes = set()
    for r in raw:
        m = r.meta
        family, label, group = m["family"], m["label"], m["group"]
        key = (family, r.regime, r.seed, group, label)
        if key not in expected or not all(math.isfinite(v) for v in r.metrics.values()):
            raise ValueError(f"Unexpected or invalid V6 record {key}")
        expected.remove(key)
        if m["test_parents"] != cfg["data"]["test"] or (r.regime in cubes and m["backend"] != "mujoco"):
            raise ValueError("Cohort mismatch")
        if family == "dino":
            hashes.add(m["checkpoint_sha256"])
            if m["backbone_trainable"] or m["registers"] != 4 or m["patches"] != (m["image_size"] // 16) ** 2:
                raise ValueError("Invalid frozen patch encoder")
            if (
                group != "example"
                and min(r.metrics["plugin_b1_latency_ms"], r.metrics["plugin_b1_p95_ms"]) <= 0
            ):
                raise ValueError("Missing plug-in timing")
        if group == "example":
            if not 0 <= r.metrics["retained_fraction"] <= 1:
                raise ValueError("Invalid patch fraction")
            continue
        if min(r.metrics["b1_latency_ms"], r.metrics["b1_p95_ms"]) <= 0:
            raise ValueError("Invalid timing")
        if group == "control":
            if r.metrics["episodes"] != cfg["eval"]["plans"] or not 0 <= r.metrics["success_pct"] <= 100:
                raise ValueError("Invalid plan count or success rate")
            if label in (M4, V5, V6) and r.readout_mode != "feat":
                raise ValueError("Readout in label-free path")
            if label in (M4, V6):
                anchors.setdefault(key[:3], set()).add(r.metrics["first_step_pct"])
            if label == V6 and r.metrics["first_action_max_abs"] != 0:
                raise ValueError("First-action anchor changed")
        else:
            exact = cfg["data"]["forks"] if label in (MOE, "hmi_sparse") else 0
            if m["resets"] != exact or m["budget"] != (
                int(label.split("_")[-1]) if label.startswith("pseudo") else exact
            ):
                raise ValueError("Incorrect fork or reset accounting")
            if sum(v for k, v in r.metrics.items() if k.endswith("_n")) != m["test_parents"]:
                raise ValueError("Contact counts do not partition the test set")
    if expected or len(hashes) != 1 or any(len(s) != 1 for s in anchors.values()):
        raise ValueError(f"Incomplete or inconsistent V6 cohort ({len(expected)} missing)")


def aggregate(raw, cfg):
    raw = [r for r in raw if r.meta["group"] != "replay"]
    verify(raw, cfg)
    cells = defaultdict(dict)
    macros = defaultdict(list)
    for r in raw:
        group, label, family = r.meta["group"], r.meta["label"], r.meta["family"]
        if group == "example":
            continue
        cells[family, r.regime, group, label][r.seed] = r
        if group == "control":
            macros[family, label, r.seed].append(r)
    for (family, label, seed), batch in macros.items():
        values = {
            k: mean(r.metrics[k] for r in batch) for k in batch[0].metrics if not k.startswith("error_t")
        }
        cells[family, "macro", "control", label][seed] = replace(
            batch[0], metrics=values, regime="macro", env_name="macro"
        )
    for (family, regime, group, label), batch in cells.items():
        refs = [M4, V5] if label == V6 else [RD if group == "control" else RIGID]
        for j, ref in enumerate(refs):
            reference = cells[family, regime, group, ref]
            metrics = {}
            for field in sorted(set.intersection(*(set(r.metrics) for r in batch.values()))):
                values = [batch[s].metrics[field] for s in cfg["seeds"]]
                if (
                    field in ("cf_r2", "success_pct", "first_step_pct")
                    or field.startswith("normalized_t")
                    or "_rmse" in field
                ):
                    baseline = [reference[s].metrics[field] for s in cfg["seeds"]]
                    stats = paired(
                        values, baseline, higher=field in ("cf_r2", "success_pct", "first_step_pct")
                    )
                else:
                    stats = dict(mean=mean(values), std=stdev(values))
                metrics.update({field + "_" + k: v for k, v in stats.items()})
            row = next(iter(batch.values()))
            yield replace(
                row,
                seed=-1,
                run_id=f"aggregate-{family}-{regime}-{label}-vs-{ref}",
                metrics=metrics,
                meta=dict(
                    family=family,
                    group="aggregate",
                    source_group=group,
                    label=label,
                    reference=ref,
                    primary=j == 0,
                    seeds=cfg["seeds"],
                    budget=row.meta["budget"],
                ),
            )


def index(rows):
    return {
        (r.meta["family"], r.regime, r.meta["label"]): r
        for r in rows
        if r.meta["group"] == "aggregate" and r.meta["primary"]
    }


def export(rows, cfg, out):
    lookup = index(rows)
    raw = [r for r in rows if r.seed >= 0 and r.meta["group"] not in ("example", "replay")]
    compact = [r for r in raw if r.meta["family"] == "compact" and r.meta["label"] == V6]
    dino = [r for r in raw if r.meta["family"] == "dino"]
    anchors = [r for r in raw if r.meta["label"] == V6]
    info = dino[0].meta
    size = info["image_size"]
    exact = next(r.meta for r in dino if r.meta["label"] == MOE)
    limits = sum(r.metrics["b1_latency_ms"] < 1 and r.metrics["b1_p95_ms"] < 1.5 for r in compact)
    overhead = sum(r.metrics["plugin_b1_latency_ms"] < 0.5 for r in dino)
    md = [
        "# HMI-JEPA V6 | Compact and frozen vision comparisons",
        "",
        f"Seeds {cfg['seeds']} · {raw[0].meta['gpu']} · {len(raw)} measurements plus two illustrative cases. "
        f"Each cohort has {cfg['data']['test']} held-out parents and {cfg['eval']['plans']} initially unsolved planning goals. "
        "Both 3D tasks use OGBench MuJoCo. Compact and frozen comparisons use matching parents, disturbances and actions.",
        "",
        "Entries are mean ± sample SD. Macros average tasks within seed before aggregation. "
        "Changes are method minus reference in percentage points with two-sided paired Student t intervals (2 df) and strict wins. "
        "Three seeds support exploratory comparisons. No multiplicity adjustment was applied.",
        "",
        "CF R² measures physical displacement. Hit → No and No → Hit are Euclidean displacement RMSE in mm. "
        "A negative R² means higher error than predicting the test mean. Detached readout probes use factual physical labels. "
        "M4, V5 and V6 control use RGB features and actions only. SR counts any success by command four. "
        "Instantaneous errors divide distance by the task tolerance and include steps after first success.",
        "",
        f"The {size} × {size} DINOv3 backbone is frozen and runs in {info['backbone_precision'].upper()}. "
        "PCA uses only factual parents. "
        f"Learned exact transports use {exact['budget'] - exact['validation_pairs']} training and "
        f"{exact['validation_pairs']} inner validation pairs. Denoised spatial uses zero forks. "
        "Nearest pairs train a V5 mixture with zero branch resets and no validation. "
        "The spatial energy predictor uses patch innovations without boxes or contact labels.",
        "",
        f"V6 matched the entire V4 first command exactly on {sum(r.metrics['episodes'] for r in anchors):,} "
        "plans across both encoders. Later commands can change success and terminal error. "
        "All baselines were refit for this comparison. The two encoders also differ in input resolution.",
        "",
        f"B1 timing uses resident RGB, CUDA graph replay, 24 warmups and {cfg['eval']['latency_iters']} synchronized events. "
        "Recurrent timing uses a populated history. Plug-in timing starts from frozen CLS and patch tokens and includes projection. "
        "Rendering and host transfers are excluded. "
        f"{limits}/{len(compact)} compact V6 measurements meet mean < 1 ms and p95 < 1.5 ms. "
        f"{overhead}/{len(dino)} DINOv3 plug-ins meet mean < 0.5 ms.",
        "",
    ]
    tex = [r"% Include with graphicx. Three seeds, sample SD, paired 95 percent t intervals (df 2)."]

    def escape(v):
        return (
            str(v)
            .replace("%", r"\%")
            .replace("±", r"$\pm$")
            .replace("²", r"$^2$")
            .replace("→", r"$\to$")
            .replace("Δ", r"$\Delta$")
            .replace("—", "--")
            .replace("_", r"\_")
        )

    def table(title, headers, body):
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
        for line in body:
            md.append("| " + " | ".join(map(str, line)) + " |")
            tex.append(" & ".join(map(escape, line)) + r" \\")
        md.append("")
        tex.extend([r"\hline\end{tabular}}", r"\end{table}", ""])

    for family, tasks in (("compact", cfg["regimes"]), ("dino", cfg["foundation"]["regimes"])):
        for regime in ("macro", *tasks):
            cohort = [r for r in rows if r.seed == -1 and r.meta["family"] == family and r.regime == regime]
            prefix = ("Compact" if family == "compact" else "Frozen DINOv3") + " / " + NAMES[regime]
            tex.append(r"\clearpage")
            table(
                prefix + " / control",
                ["Policy", "SR %", "First SR %", "Reference", "Δ pp", "95% CI", "Wins"],
                [
                    [
                        LABELS[r.meta["label"]],
                        format_stat(r, "success_pct"),
                        format_stat(r, "first_step_pct"),
                        LABELS[r.meta["reference"]],
                        *format_delta(r, "success_pct"),
                    ]
                    for r in cohort
                    if r.meta["source_group"] == "control"
                ],
            )
            table(
                prefix + " / normalized error",
                ["Policy", "Step 1", "Step 2", "Step 3", "Step 4"],
                [
                    [LABELS[k]]
                    + [format_stat(lookup[family, regime, k], f"normalized_t{i}") for i in range(1, 5)]
                    for k in CONTROL
                ],
            )
            if regime in cfg["foundation"]["regimes"]:
                pred = [lookup[family, regime, k] for k in PREDICTION]
                table(
                    prefix + " / displacement and contact errors",
                    ["Transport", "CF R² %", "Hit → No mm", "No → Hit mm", "Δ vs CWM", "95% CI", "Wins"],
                    [
                        [
                            LABELS[r.meta["label"]],
                            *[format_stat(r, k) for k in ("cf_r2", "hit_to_no_rmse_mm", "no_to_hit_rmse_mm")],
                            *format_delta(r, "cf_r2"),
                        ]
                        for r in pred
                    ],
                )
            keys = ["b1_latency_ms", "b1_p95_ms"]
            if family == "dino":
                keys += ["plugin_b1_latency_ms", "plugin_b1_p95_ms"]
            table(
                prefix + " / latency (ms)",
                ["Policy", "RGB mean", "RGB p95"]
                + (["Plug-in mean", "Plug-in p95"] if family == "dino" else []),
                [
                    [LABELS[r.meta["label"]]] + [format_stat(r, k) for k in keys]
                    for r in cohort
                    if r.meta["primary"]
                ],
            )
    examples = [r for r in rows if r.meta["group"] == "example"]
    table(
        "DINOv3 / seed 0 illustrative events",
        ["Event", "Parent", "Retained %", "CWM mm", "Spatial mm"],
        [
            [
                r.meta["label"].replace("_to_", " → "),
                r.metrics["parent_index"],
                f"{100 * r.metrics['retained_fraction']:.2f}",
                f"{r.metrics['rigid_cwm_error_mm']:.3f}",
                f"{r.metrics['hmi_0_denoised_error_mm']:.3f}",
            ]
            for r in examples
        ],
    )
    md.append(
        "Examples use the upper half of factual patch motion per stratum, then minimum or maximum retention. Prediction errors never enter selection. The dual replay uses the first eligible seed-0 goal in each 3D regime."
    )
    md.append("")
    table(
        "Compact / seed 0 replay errors (mm)",
        ["Task", "Policy", "Parent", "Step 1", "Step 2", "Step 3", "Step 4"],
        [
            [NAMES[r.regime], LABELS[r.meta["label"]], r.meta["parent_index"]]
            + [f"{r.metrics[f'error_t{i}_mm']:.3f}" for i in range(1, 5)]
            for r in rows
            if r.meta["group"] == "replay"
        ],
    )
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "tables.tex").write_text("\n".join(tex) + "\n")


def publish(cfg, store, out):
    from .replay_v6 import replay_first

    raw = store.load_all()
    verify(raw, cfg)
    for name in cfg["foundation"]["regimes"]:
        parent, _, films = replay_first(out, name)
        for key, (errors, _) in films.items():
            row = next(
                r
                for r in raw
                if r.seed == 0
                and r.regime == name
                and r.meta["family"] == "compact"
                and r.meta["label"] == key
            )
            values = {f"error_t{i}_mm": float(1000 * e[0]) for i, e in enumerate(errors, 1)}
            store.append(
                replace(
                    row,
                    run_id="replay-" + row.run_id,
                    metrics=values,
                    meta=dict(
                        group="replay", family="compact", label=key, parent_index=parent, backend="mujoco"
                    ),
                )
            )
    for r in aggregate(raw, cfg):
        store.append(r)
    export(store.load_all(), cfg, out)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    store.path.replace(out / "metrics.jsonl")
