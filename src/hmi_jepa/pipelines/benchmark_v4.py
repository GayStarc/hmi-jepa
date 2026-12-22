"""Reproducible matched-budget visual transport and control comparisons."""

import argparse
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml

from .. import ENV_REGISTRY, SAMPLER_REGISTRY
from ..eval import ResultRecord, ResultStore, compute_cf_r2
from ..models import CounterfactualPolicy
from .benchmark_data import collect_splits
from .benchmark_training import (
    active_order,
    build_actor,
    build_head,
    calibrate_gate,
    calibrate_world,
    encode_queries,
    fit_head,
    predict,
    pseudo_pairs,
    train_actor,
    train_world,
)
from .rollouts import plan_data, plan_indices, rollout, save_demo
from .train_pipeline import resolve_device


def score_predictions(pred, test, spec, scale, initial):
    """Score physical displacement. The ground truth start enters evaluation only."""
    region = slice(*spec["target"])
    with torch.no_grad():
        delta = ((pred - initial) * scale).cpu().numpy()[:, region]
    true = (test.target - test.states)[:, region]
    metrics = {"cf_r2": compute_cf_r2(delta, true)}
    if spec["env"] in ("contact_push", "ogbench_cube_3d"):
        for i, j, label in [
            (0, 0, "no_to_no"),
            (1, 0, "hit_to_no"),
            (0, 1, "no_to_hit"),
            (1, 1, "hit_to_hit"),
        ]:
            mask = (test.contacts == [i, j]).all(1)
            metrics[label + "_n"] = int(mask.sum())
            if mask.any():
                e = delta[mask] - true[mask]
                unit = "_mm" if spec["env"] == "ogbench_cube_3d" else ""
                metrics[label + "_rmse" + unit] = float(
                    np.sqrt(np.mean(np.sum(e * e, axis=1))) * (1000 if unit else 1)
                )
    return metrics


def benchmark_latency(policy, inputs, cfg):
    return policy.benchmark(
        inputs, compile_model=cfg["eval"]["compile"], n_iters=cfg["eval"]["latency_iters"]
    )


def run_regime(cfg, name, device, store, out):
    spec = cfg["regimes"][name]
    env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
    try:
        run_comparisons(cfg, name, device, store, out, env)
    finally:
        if hasattr(env, "close"):
            env.close()


def run_comparisons(cfg, name, device, store, out, env):
    seed, spec, train, evaluation = cfg["seed"], cfg["regimes"][name], cfg["train"], cfg["eval"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    backend = getattr(env, "backend", "analytic_2d")
    print(f"{name} | {backend} | collecting RGB", flush=True)
    if env.verify_exact_restoration(4, seed) != 0:
        raise RuntimeError("Snapshot replay is not exact")
    factual, logs, pool, test, split = collect_splits(env, cfg["data"], seed, device)
    print(f"{name} | fitting factual JEPA", flush=True)
    wm, cache, scale = calibrate_world(cfg, train_world(cfg, env, factual), factual)
    exact = encode_queries(wm, pool)
    testing = encode_queries(wm, test)
    gate = calibrate_gate(cfg, wm, cache)
    obs_inputs = (test.parent, test.a, test.observed, test.b)
    cfg_meta = dict(
        backend=backend,
        device=str(device),
        test_parents=len(test.a),
        tolerance=spec["tolerance"],
        horizon=evaluation["horizon"],
        target=spec["target"],
        compiled=evaluation["compile"],
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        torch=str(torch.__version__),
        factual=len(factual.action),
    )

    def record(
        group,
        label,
        metrics,
        *,
        mode="readout",
        transport="none",
        controller="none",
        budget=0,
        geometry=False,
        **meta,
    ):
        row = ResultRecord(
            f"{name}-{group}-{label}-{budget}-s{seed}",
            env.name,
            name,
            cfg["encoder"]["name"],
            (cfg["geometry"] if geometry else cfg)["regularizer"]["name"],
            transport,
            controller,
            mode,
            seed,
            metrics,
            dict(cfg_meta, group=group, label=label, budget=budget, **meta),
        )
        store.append(row)

    def mixture(world, calibrated):
        head = build_head(cfg, "hmi_moe", world, cache[-1].shape[1])
        head.floor_coef.copy_(calibrated.floor_coef)
        head.calibrated.copy_(calibrated.calibrated)
        if head.spatial is not None:
            head.spatial = deepcopy(calibrated.spatial)
        return head

    def fit_readout(head, world, pairs, factor):
        # Only readout transport uses physical labels from the inner validation fold.
        # The controller, scoring ensemble and budget sweeps never access this fold.
        val = pairs[split:]
        delta = torch.as_tensor(pool.target[split:] - pool.states[split:], device=device, dtype=val.z.dtype)
        target = world.probe_readout(val.z) + delta / factor
        return fit_head(head, pairs[:split], train, val, target)

    def evaluate_head(label, head_name, head, world, data, factor, budget, geometry=False):
        with torch.no_grad():
            pred, info = predict(head, data)
            metrics = score_predictions(pred, test, spec, factor, world.probe_readout(data.z))
            if "raw_correction" in info:
                raw = data.mb + info["anchor"] + info["raw_correction"]
                metrics["unshrunk_cf_r2"] = score_predictions(
                    raw, test, spec, factor, world.probe_readout(data.z)
                )["cf_r2"]
                metrics["mean_shrinkage"] = head.shrinkage[slice(*spec["target"])].mean().item()
            if "k_gate" in info:
                metrics["k_mean"] = info["k_gate"][:, slice(*spec["target"])].mean().item()
                hit_no = test.contacts[:, 0] & ~test.contacts[:, 1]
                if hit_no.any():
                    metrics["k_hit_to_no"] = info["k_gate"][hit_no, slice(*spec["target"])].mean().item()
            policy = CounterfactualPolicy(world, transport=head, readout_mode="readout")
            torch.testing.assert_close(policy(*(x[:8] for x in obs_inputs)), pred[:8], atol=2e-4, rtol=2e-4)
            metrics.update(benchmark_latency(policy, obs_inputs, cfg))
        record(
            "prediction",
            label,
            metrics,
            transport=head_name,
            budget=budget,
            geometry=geometry,
            train_pairs=split if budget else 0,
        )
        print(f"  {label:<22} {metrics['cf_r2']:7.2f}%  B1 {metrics['b1_latency_ms']:.3f} ms", flush=True)

    for key in cfg["transports"]:
        if key == "hmi_0_denoised":
            head = gate
        elif key == "hmi_moe":
            head = mixture(wm, gate)
        else:
            head = build_head(cfg, key, wm, cache[-1].shape[1])
        learned = hasattr(head, "compute_symmetric_loss")
        if learned:
            head = fit_readout(head, wm, exact, scale)
        evaluate_head(key, key, head, wm, testing, scale, len(pool.a) if learned else 0)

    print(f"{name} | matched fork budgets", flush=True)
    budgets = evaluation["budgets"]
    random = SAMPLER_REGISTRY.build("random", **cfg["samplers"]["random"])
    order = random.sample(split, split, torch.Generator().manual_seed(seed)).to(device)
    active = active_order(cfg, wm, exact[:split], order)
    sampler = SAMPLER_REGISTRY.build("pseudo_fork", **cfg["samplers"]["pseudo_fork"])
    pseudo = pseudo_pairs(wm, logs, sampler, max(budgets))
    for budget in budgets:
        if budget > split:
            raise ValueError("Budget exceeds acquisition pool")
        for method, data in (
            ("random", exact[order[:budget]]),
            ("ensemble", exact[active[:budget]]),
            ("pseudo_fork", pseudo[:budget]),
        ):
            torch.manual_seed(seed + budget)
            # Limit updates at low P. All acquisition arms use the same schedule.
            schedule = dict(train, head_steps=min(train["head_steps"], max(8, budget // 4)))
            head = fit_head(mixture(wm, gate), data, schedule)
            with torch.no_grad():
                metrics = score_predictions(
                    predict(head, testing)[0], test, spec, scale, wm.probe_readout(testing.z)
                )
            record(
                "scaling",
                method,
                metrics,
                transport="hmi_moe",
                budget=budget,
                steps=schedule["head_steps"],
                resets=0 if method == "pseudo_fork" else budget,
                warm_start=evaluation["warm_start"] if method == "ensemble" else 0,
            )

    print(f"{name} | closed-loop control", flush=True)
    indices = plan_indices(test, spec, evaluation["plans"])
    if not len(indices):
        raise ValueError(f"No nontrivial planning targets in {name}. Increase test size.")
    plan = plan_data(test, indices)
    feat_pairs = encode_queries(wm, pool, "feat")[:split]
    direct = train_actor(cfg, wm, "hmi_intact_direct", "readout", cache, exact[:split])
    demo = {}
    variants = [(k, v["mode"]) for k, v in cfg["controllers"].items()] + [("hmi_intact_direct", "feat")]
    for key, mode in variants:
        if key == "hmi_intact_direct" and mode == "readout":
            actor = direct
        elif key == "intact_direct":
            actor = direct.factual_actor
        elif key == "cwm_intact_direct":
            actor = build_actor(cfg, wm, key, mode)
            actor.actor = direct.factual_actor
        elif key == "belief_hmi_intact_direct":
            actor = build_actor(cfg, wm, key, mode)
            actor.load_state_dict(direct.state_dict())
        else:
            torch.manual_seed(seed)
            actor = train_actor(cfg, wm, key, mode, cache, feat_pairs)
        policy = CounterfactualPolicy(wm, controller=actor, readout_mode=mode).eval()
        errors, _ = rollout(env, policy, plan, spec, evaluation["horizon"])
        metrics = {
            "success_pct": float(100 * (errors.min(0) <= spec["tolerance"]).mean()),
            "first_step_pct": float(100 * (errors[0] <= spec["tolerance"]).mean()),
            "final_error": float(errors[-1].mean()),
            "episodes": len(indices),
        }
        inputs = (test.parent, test.a, test.observed, test.goal)
        if key == "belief_hmi_intact_direct":
            inputs += (testing.ya - testing.ma,)
        metrics.update(benchmark_latency(policy, inputs, cfg))
        label = key + ("_feat" if key == "hmi_intact_direct" and mode == "feat" else "")
        budget = 0 if key in ("intact_direct", "cwm_intact_direct") else split
        record("control", label, metrics, controller=key, mode=mode, budget=budget)
        print(f"  {label:<26} SR {metrics['success_pct']:5.1f}%  n={len(indices)}", flush=True)
        if key in ("cwm_intact_direct", "hmi_intact_subspace"):
            demo[key] = policy
    if name == "cube_contact":
        save_demo(out / "cube_demo.pt", test, indices, demo, cfg, backend)

    print(f"{name} | A-JEPA geometry", flush=True)
    torch.manual_seed(seed)
    geometry_world = train_world(cfg, env, factual, geometry=True)
    for bounded in (True, False):
        torch.manual_seed(seed)
        geo, geo_cache, geo_scale = calibrate_world(cfg, deepcopy(geometry_world), factual, bounded=bounded)
        geo_gate = calibrate_gate(cfg, geo, geo_cache)
        geo_pool = encode_queries(geo, pool)
        geo_test = encode_queries(geo, test)
        head = fit_readout(mixture(geo, geo_gate), geo, geo_pool, geo_scale)
        evaluate_head(
            "geometry_bounded" if bounded else "geometry_moe",
            "hmi_moe",
            head,
            geo,
            geo_test,
            geo_scale,
            len(pool.a),
            True,
        )


def run(cfg):
    from .report_v4 import export_summary

    started = time.perf_counter()
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg["device"])
    torch.set_num_threads(4)
    # Keep visual features consistent across cuDNN batch-size algorithms.
    if device.type == "cuda":
        if hasattr(torch.backends.cudnn, "conv"):
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        else:
            torch.backends.cudnn.allow_tf32 = False
    print(
        f"Benchmarking {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}", flush=True
    )
    # Publish only a complete ledger. Never append a rerun to an earlier cohort.
    store = ResultStore(out / "metrics.partial.jsonl")
    store.path.unlink(missing_ok=True)
    for name in cfg["regimes"]:
        run_regime(cfg, name, device, store, out)
    export_summary(store, out)
    store.path.replace(out / "metrics.jsonl")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Saved {out} in {time.perf_counter() - started:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/benchmark_v4.yaml")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.compile:
        cfg["eval"]["compile"] = True
    run(cfg)


if __name__ == "__main__":
    main()
