"""Validate the full matched ledger before publishing paired-seed tables."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import math

import yaml

from ..eval import ResultStore


SHARED = ["LeWM", "CWM", "Fork-JEPA", "A2-JEPA"]
PRED = SHARED + ["A-JEPA", "HMI-JEPA", "A-JEPA+Unwarp", "HMI-0 (Denoised Spatial)"]
CTRL = SHARED + ["INTACT", "HMI-JEPA", "cwm_intact_direct", "hmi_intact_subspace"]
TASKS = ["gain_reach", "contact_push", "wall_bounce", "cube_push", "scene_drawer", "scene_button"]


def verify(rows, cfg):
    if cfg["seeds"] != [0, 1, 2] or set(cfg["regimes"]) != set(TASKS):
        raise ValueError("V7 requires six tasks and three paired seeds")
    expected = {(name, seed, group, label)
                for name in TASKS for seed in cfg["seeds"]
                for group, labels in [("prediction", PRED), ("control", CTRL)] for label in labels}
    plans, first = {}, defaultdict(set)
    for row in rows:
        name, seed, m, v = row.regime, row.seed, row.meta, row.metrics
        group, label = m["group"], m["label"]
        key = name, seed, group, label
        if key not in expected or not all(map(math.isfinite, v.values())):
            raise ValueError(f"Unexpected, duplicate or nonfinite row {key}")
        expected.remove(key)
        if m["parent_overlap"] != 0 or m["split"] != round(cfg["data"]["forks"] * .85):
            raise ValueError(f"Invalid split {key}")
        if name in TASKS[3:] and m["backend"] != "mujoco":
            raise ValueError(f"Invalid simulator {key}")
        if (plans.setdefault((name, seed), m["plans"]) != m["plans"]
                or len(set(m["plans"])) != cfg["eval"]["plans"]):
            raise ValueError(f"Unmatched plans {key}")
        if group == "control":
            if v["episodes"] != cfg["eval"]["plans"] or not 0 <= v["first_step_pct"] <= v["success_pct"] <= 100:
                raise ValueError(f"Invalid success rates {key}")
            if min(v["b1_latency_ms"], v["b64_latency_ms"]) <= 0:
                raise ValueError(f"Invalid timing {key}")
            if label in ("HMI-JEPA", "hmi_intact_subspace"):
                first[name, seed].add(v["first_step_pct"])
                if row.readout_mode != "feat" or len(first[name, seed]) != 1:
                    raise ValueError(f"Invalid anchor {key}")
            if label == "HMI-JEPA" and v["first_action_max_abs"] != 0:
                raise ValueError(f"Anchor drift {key}")
        elif m["forks"] != (cfg["data"]["forks"] if label == "HMI-JEPA" else 0):
            raise ValueError(f"Wrong fork budget {key}")
    if expected or len({r.run_id for r in rows}) != len(rows):
        raise ValueError(f"Incomplete ledger or duplicate IDs: {sorted(expected)}")


def publish(cfg):
    out = Path(cfg["output_dir"])
    rows = []
    for task in TASKS:
        for seed in cfg["seeds"]:
            rows.extend(ResultStore(out / "jobs" / f"{task}-{seed}.jsonl").load_all())
    verify(rows, cfg)
    index = defaultdict(list)
    for r in rows:
        index[r.regime, r.meta["group"], r.meta["label"]].append(r)

    md = [
        "# HMI-JEPA V7 · six tasks", "",
        "Entries are mean ± sample SD over seeds 0, 1 and 2. Each seed uses 3,072 factual transitions, "
        "112 five-step histories, 326 training forks, 58 inner validation forks and 768 held-out parents. "
        "All five parent sets are pairwise disjoint. Only the mixture uses validation for checkpoint and shrinkage selection.",
        "",
        "Each controller retries the same 64 nontrivial image goals per seed with the original disturbance fixed "
        "through four steps. Success by step 4 counts any successful step. Normalized error is distance divided "
        "by task tolerance. Button goals require a bit change. Success requires the correct bit and EE distance "
        "at most 20 mm on the same step. Button normalized error is the maximum of twice the bit error and "
        "EE distance divided by 20 mm.", "",
        "Wall-Bounce uses XY distance at tolerance 0.12. A wall hit includes arena boundaries. "
        "Ghost RMSE is the root mean squared target displacement error on factual-hit, alternative-miss pairs. "
        "Gain-Reach has no contact event. A dash denotes an empty stratum. Button R² and ghost error use "
        "unrounded scores. Accuracy thresholds at 0.5.", "",
        "Latency is synchronized eager CUDA-event time in ms per resident RGB batch, with 24 warmups and "
        "100 measurements. Simulation and transfers are excluded. HMI-JEPA timing includes populated history. "
        "Graph replay is reported separately for deterministic actors. CEM samples 3 × 128 candidates. "
        "Direct controllers sample zero candidates.", "",
        "Method names denote the in-repository implementations. The readout methods use detached state probes. "
        "The subspace and unified controllers use visual features. HMI-JEPA prediction uses the denoised "
        "spatial gate plus the V5 mixture. Control uses the V6 unified actor.", "",
    ]
    tex = [r"% Requires graphicx. Entries are mean and sample SD across three seeds."]
    def table(title, headers, data):
        md.extend(["### " + title, "", "| " + " | ".join(headers) + " |",
                   "|---|" + "---:|" * (len(headers) - 1)])
        def esc(x):
            return x.replace("_", r"\_").replace("%", r"\%").replace("±", r"\(\pm\)").replace("²", r"\(^{2}\)")
        tex.extend([r"\begin{table}[htbp]\centering", r"\caption{" + esc(title) + "}",
                    r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + "r" * (len(headers)-1) + "}",
                    r"\hline", " & ".join(map(esc, headers)) + r" \\\hline"])
        for line in data:
            md.append("| " + " | ".join(line) + " |")
            tex.append(" & ".join(map(esc, line)) + r" \\")
        md.append("")
        tex.extend([r"\hline\end{tabular}}", r"\end{table}", ""])

    def stat(values, digits=2):
        if not values:
            return "--"
        if len(values) != 3:
            raise ValueError("Incomplete seed statistic")
        return f"{mean(values):.{digits}f} ± {stdev(values):.{digits}f}"

    def cell(task, group, label, metric, factor=1, digits=2):
        return stat([r.metrics[metric] * factor for r in index[task, group, label]
                     if metric in r.metrics], digits)

    for group, labels, metric, title in [
        ("prediction", PRED, "cf_r2", "Counterfactual displacement R² (%)"),
        ("control", CTRL, "success_pct", "Success by step 4 (%)"),
        ("control", CTRL, "first_step_pct", "First-step success (%)"),
        ("control", CTRL, "b1_latency_ms", "Eager B1 latency (ms)"),
        ("control", CTRL, "b64_latency_ms", "Eager B64 batch latency (ms)"),
        ("control", CTRL[4:], "graph_b1_latency_ms", "Graph B1 latency (ms)"),
        ("control", CTRL[4:], "graph_b64_latency_ms", "Graph B64 batch latency (ms)"),
    ]:
        if metric.startswith("graph_") and not cfg["eval"]["cuda_graph"]:
            continue
        table(title, ["Method", *TASKS], [[label] + [
            cell(t, group, label, metric, digits=3 if "latency" in metric else 2)
            for t in TASKS] for label in labels])

    table("Hit-to-no-hit ghost RMSE", ["Method", "Gain", "Push", "Wall", "Cube (mm)", "Drawer (mm)", "Bit"],
          [[label] + [cell(t, "prediction", label, "hit_to_no_rmse", 1000 if t in TASKS[3:5] else 1, 4)
                      for t in TASKS] for label in PRED])
    table("Contact or toggle rate (%) across both branches and ghost counts",
          ["Task", "Train", "Validation", "Test", "Ghost N"],
          [[t] + [stat([100 * r.meta[k] for r in index[t, "prediction", "CWM"]])
                  for k in ("hit_train", "hit_val", "hit_test")] +
           [cell(t, "prediction", "CWM", "hit_to_no_n")] for t in TASKS])
    for task in TASKS:
        table(task + " normalized control error", ["Method", "Step 1", "Step 2", "Step 3", "Step 4"],
              [[label] + [cell(task, "control", label, f"normalized_t{i}", digits=3)
                          for i in range(1, 5)] for label in CTRL])
    table("Button prediction", ["Method", "Bit accuracy (%)", "Predicted toggle (%)", "EE error (mm)"],
          [[label] + [cell("scene_button", "prediction", label, k)
                      for k in ("button_accuracy_pct", "toggle_pct", "ee_error_mm")] for label in PRED])
    for key, title in [("button_accuracy_pct", "bit accuracy (%)"), ("toggle_pct", "toggle rate (%)"),
                       ("ee_error_mm", "EE error (mm)")]:
        table("Button control " + title, ["Method", "Step 1", "Step 2", "Step 3", "Step 4"],
              [[label] + [cell("scene_button", "control", label, f"{key}_t{i}")
                          for i in range(1, 5)] for label in CTRL])

    ledger = ResultStore(out / "metrics.partial.jsonl")
    ledger.path.unlink(missing_ok=True)
    for row in rows:
        ledger.append(row)
    ledger.path.replace(out / "metrics.jsonl")
    (out / "summary.md").write_text("\n".join(md))
    (out / "tables.tex").write_text("\n".join(tex))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
