"""Matched compact and frozen-foundation V6 comparison with real simulator rollouts."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from .. import ENV_REGISTRY, SAMPLER_REGISTRY
from ..eval import ResultRecord, ResultStore
from ..models import CounterfactualPolicy, VisualJEPAWorldModel
from ..models.dinov3_adapter import spatial_maps
from . import v5_data, v6_data
from .benchmark_training import (
    build_actor,
    build_head,
    calibrate_gate,
    calibrate_world,
    encode_queries,
    fit_head,
    predict,
    pseudo_pairs,
    train_actor,
    train_precision,
    train_world,
)
from .benchmark_v4 import score_predictions
from .rollouts import plan_data, plan_indices, rollout, save_demo
from .train_pipeline import resolve_device
from .v6_training import cache_features, fingerprint, train_unified

V6 = "unified_hmi_v6"
M4 = "hmi_intact_subspace"
V5 = "subspace_belief_v5"
RD = "hmi_intact_direct"
CWM = "cwm_intact_direct"
DIRECT = "intact_direct"
DENOISED = "hmi_0_denoised"
MIXTURE = "hmi_moe_v5"


def verify_matched(cfg, name, seed):
    """Only the rendered RGB can differ across resolutions, including training splits."""
    low = v5_data.cache_path(v6_data.compact_source(cfg, name, seed), name, seed)
    high = v5_data.cache_path(v6_data.foundation_config(cfg), name, seed)
    with np.load(low, allow_pickle=False) as compact, np.load(high, allow_pickle=False) as frozen:
        if set(compact.files) != set(frozen.files):
            raise ValueError("Compact and foundation cohort schemas differ")
        for field in compact.files:
            if not field.endswith(("_parent", "_observed", "_goal")):
                np.testing.assert_array_equal(compact[field], frozen[field], err_msg=field)


@torch.no_grad()
def case_study(gate, testing, test, world, scale, preds, save_path, record):
    """Illustrate high-motion events ranked by predicted retention, never by endpoint error."""
    spatial = gate.spatial
    grid = world.encoder.grid_size
    changes, ratio, kept = spatial_maps(spatial, testing.z, testing.b, testing.ca, grid)
    fraction = kept.sum((1, 2)) / changes.sum((1, 2)).clamp_min(1e-8)
    initial = world.probe_readout(testing.z)
    cases = []
    for j, label in [(0, "hit_to_no"), (1, "hit_to_hit")]:
        ids = np.flatnonzero((test.contacts == [True, bool(j)]).all(1))
        if not len(ids):
            raise ValueError("Missing contact stratum")
        motion = changes[ids].mean((1, 2))
        high = torch.as_tensor(ids, device=motion.device)[motion >= motion.median()]
        i = int(high[fraction[high].argmax() if j else fraction[high].argmin()])
        snap = test.snapshots[i]
        stats = {"parent_index": i, "retained_fraction": fraction[i].item()}
        for key in ("rigid_cwm", DENOISED):
            delta = ((preds[key][i] - initial[i]) * scale).cpu().numpy()[3:]
            stats[key + "_error_mm"] = float(
                np.linalg.norm(delta - (test.target[i] - test.states[i])[3:]) * 1000
            )
        record("example", label, stats, case_rule="upper half by patch motion, then retention extreme")
        cases.append(
            dict(
                index=i,
                state=torch.as_tensor(snap.state),
                integration=torch.as_tensor(snap.meta["integration"]),
                eps=torch.as_tensor(test.disturbances[i]),
                a=test.a[i].cpu(),
                b=test.b[i].cpu(),
                target=torch.as_tensor(test.target[i]),
                changes=changes[i].cpu(),
                ratio=ratio[i].cpu(),
                kept=kept[i].cpu(),
            )
        )
    torch.save(cases, save_path)


@torch.inference_mode()
def timing(cfg, policy, inputs, foundation, recurrent=False):
    options = dict(
        n_iters=cfg["eval"]["latency_iters"],
        cuda_graph=cfg["eval"]["cuda_graph"],
        batches=(1,),
        replan=recurrent,
    )
    if recurrent:
        # Time a populated history and per-row reset mask so the recurrent
        # update cannot disappear from the captured graph.
        _, state = policy(*inputs)
        inputs = (*inputs, state, inputs[1].new_zeros(len(inputs[1]), dtype=torch.bool))
    metrics = policy.benchmark(inputs, **options)
    if foundation:
        plugin = policy.benchmark(inputs, head_only=True, **options)
        metrics.update({"plugin_" + k: v for k, v in plugin.items()})
    return metrics


def benchmark_cohort(base, name, seed, foundation, device, store):
    cfg = dict(v6_data.foundation_config(base) if foundation else base, seed=seed)
    spec = cfg["regimes"][name]
    env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
    try:
        if env.verify_exact_restoration(4, seed) != 0:
            raise RuntimeError("Non-exact simulator replay")
        run_models(base, cfg, name, seed, foundation, device, store, env)
    finally:
        if hasattr(env, "close"):
            env.close()


def run_models(base, cfg, name, seed, foundation, device, store, env):
    out = Path(cfg["output_dir"])
    spec = cfg["regimes"][name]
    train = cfg["train"]
    enc = cfg["encoder"]
    family = "dino" if foundation else "compact"
    backend = getattr(env, "backend", "analytic_2d")
    source = cfg if foundation else dict(v6_data.compact_source(cfg, name, seed), seed=seed)
    factual, logs, pool, test, split = v5_data.load(source, name, device, backend)
    if foundation:
        verify_matched(base, name, seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    meta = dict(
        family=family,
        backend=backend,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        torch=str(torch.__version__),
        image_size=test.parent.shape[-1],
        factual=len(factual.action),
        test_parents=len(test.a),
        tolerance=spec["tolerance"],
        horizon=cfg["eval"]["horizon"],
        cuda_graph=cfg["eval"]["cuda_graph"] and device.type == "cuda",
        latency_iters=cfg["eval"]["latency_iters"],
    )
    raw_test = test
    if foundation:
        reg = cfg["regularizer"]
        wm = (
            VisualJEPAWorldModel(
                enc["name"],
                enc["kwargs"],
                reg["name"],
                reg["kwargs"],
                env.action_dim,
                env.readout_dim,
                hidden_dim=128,
                residual_readout=True,
            )
            .to(device)
            .eval()
        )
        backbone = wm.encoder.backbone
        before = fingerprint(backbone)
        meta.update(
            checkpoint_sha256=before,
            backbone_precision="fp16" if wm.encoder.autocast else "fp32",
            backbone_trainable=sum(p.numel() for p in backbone.parameters() if p.requires_grad),
            patches=wm.encoder.grid_size**2,
            registers=wm.encoder.prefix - 1,
        )
        factual, logs, pool, test = cache_features(
            wm, [factual, logs, pool, test], cfg["foundation"]["batch"]
        )
    else:
        wm = train_world(cfg, env, factual)
    wm, cache, scale = calibrate_world(cfg, wm, factual)
    exact = encode_queries(wm, pool)
    testing = encode_queries(wm, test)
    gate = calibrate_gate(cfg, wm, cache)

    def record(
        group, label, metrics, *, budget=0, mode="readout", transport="none", controller="none", **extra
    ):
        record = ResultRecord(
            f"{family}-{name}-{group}-{label}-{budget}-s{seed}",
            env.name,
            name,
            enc["name"],
            "frozen_pca" if foundation else cfg["regularizer"]["name"],
            transport,
            controller,
            mode,
            seed,
            metrics,
            dict(meta, group=group, label=label, budget=budget, **extra),
        )
        store.append(record)
        print(
            f"  {label:<25} P={budget:<4}",
            {
                k: round(v, 4)
                for k, v in metrics.items()
                if k in ("success_pct", "cf_r2", "b1_latency_ms", "plugin_b1_latency_ms", "retained_fraction")
            },
            flush=True,
        )

    def anchored():
        head = build_head(cfg, MIXTURE, wm, cache[-1].size(1))
        head.load_state_dict(gate.state_dict(), strict=False)
        head.spatial.requires_grad_(False)
        return head

    if name in cfg["foundation"]["regimes"]:
        inputs = tuple(x[:1] for x in (raw_test.parent, raw_test.a, raw_test.observed, raw_test.b))
        predictions = {}

        def evaluate(label, key, head, budget, resets):
            with torch.no_grad():
                pred, _ = predict(head, testing)
                predictions[label] = pred
                metrics = score_predictions(pred, test, spec, scale, wm.probe_readout(testing.z))
                policy = CounterfactualPolicy(wm, transport=head, readout_mode="readout").eval()
                online = policy(*inputs)
                metrics["cached_live_max_abs"] = (online - pred[:1]).abs().max().item()
                torch.testing.assert_close(online, pred[:1], rtol=0.001, atol=0.001)
                metrics.update(timing(cfg, policy, inputs, foundation))
            record(
                "prediction",
                label,
                metrics,
                transport=key,
                budget=budget,
                resets=resets,
                validation_pairs=len(pool.a) - split if resets else 0,
            )

        for key in cfg["transports"]:
            if key == DENOISED:
                head = gate
            elif key == MIXTURE:
                head = anchored()
            else:
                head = build_head(cfg, key, wm, cache[-1].size(1))
            learned = hasattr(head, "compute_symmetric_loss")
            if learned:
                delta = torch.as_tensor(
                    pool.target[split:] - pool.states[split:], device=device, dtype=exact.z.dtype
                )
                target = wm.probe_readout(exact.z[split:]) + delta / scale
                fit_head(head, exact[:split], train, exact[split:], target)
            n = len(pool.a) if learned else 0
            evaluate(key, key, head, n, n)
        sampler = SAMPLER_REGISTRY.build("pseudo_fork", **cfg["samplers"]["pseudo_fork"])
        pseudo = pseudo_pairs(wm, logs, sampler, max(cfg["eval"]["budgets"]))
        for budget in cfg["eval"]["budgets"]:
            torch.manual_seed(seed + budget)
            schedule = dict(train, head_steps=min(train["head_steps"], max(8, budget // 4)))
            head = fit_head(anchored(), pseudo[:budget], schedule)
            evaluate(f"pseudo_{budget}", MIXTURE, head, budget, 0)
        if foundation and name == "cube_contact" and seed == 0:
            case_study(gate, testing, raw_test, wm, scale, predictions, out / "heatmap_cases.pt", record)

    indices = plan_indices(raw_test, spec, cfg["eval"]["plans"])
    if len(indices) != cfg["eval"]["plans"]:
        raise ValueError("Insufficient eligible goals")
    plan = plan_data(raw_test, indices)
    feat = encode_queries(wm, pool, "feat")[:split]
    torch.manual_seed(seed)
    direct = train_actor(cfg, wm, RD, "readout", cache, exact[:split])
    cwm = build_actor(cfg, wm, CWM, "readout")
    cwm.actor = direct.factual_actor
    torch.manual_seed(seed)
    m4 = train_actor(cfg, wm, M4, "feat", cache, feat)
    torch.manual_seed(seed)
    v5 = train_precision(cfg, wm, m4, feat, logs)
    torch.manual_seed(seed)
    v6 = train_unified(cfg, wm, m4, v5, feat, logs)
    actors = {DIRECT: direct.factual_actor, CWM: cwm, RD: direct, M4: m4, V5: v5, V6: v6}
    policies = {}
    inp = tuple(plan[k] for k in ("parent", "action", "observed", "goal"))
    for key, actor in actors.items():
        mode = cfg["controllers"][key]["mode"]
        policy = CounterfactualPolicy(wm, controller=actor, readout_mode=mode).eval()
        policies[key] = policy
        if key == V6:
            with torch.inference_mode():
                anchor = policies[M4](*inp)
                first, _ = policy(*inp)
                if not torch.equal(anchor, first):
                    raise AssertionError("Unified first action departed from M4")
        errors, _ = rollout(env, policy, plan, spec, cfg["eval"]["horizon"])
        tol = spec["tolerance"]
        metrics = dict(
            success_pct=float(100 * (errors.min(0) <= tol).mean()),
            first_step_pct=float(100 * (errors[0] <= tol).mean()),
            episodes=len(indices),
        )
        if key == V6:
            metrics["first_action_max_abs"] = (first - anchor).abs().max().item()
        for t, error in enumerate(errors, 1):
            metrics[f"error_t{t}"] = float(error.mean())
            metrics[f"normalized_t{t}"] = float(error.mean() / tol)
        metrics.update(timing(cfg, policy, tuple(x[:1] for x in inp), foundation, key in (V5, V6)))
        record(
            "control",
            key,
            metrics,
            controller=key,
            mode=mode,
            budget=0 if key in (CWM, DIRECT) else split,
            history_steps=len(logs.action) if key in (V5, V6) else 0,
        )
    if foundation:
        if fingerprint(backbone) != before or backbone.training:
            raise AssertionError("DINO parameters or mode changed")
    elif name in cfg["foundation"]["regimes"] and seed == 0:
        save_demo(
            out / f"{name}_demo.pt",
            raw_test,
            indices[:1],
            {key: policies[key] for key in (CWM, V6)},
            cfg,
            backend,
        )


def run(cfg):
    start = time.perf_counter()
    if cfg["seeds"] != [0, 1, 2]:
        raise ValueError("The V6 release uses three paired seeds [0,1,2]")
    v6_data.prepare(cfg)
    device = resolve_device(cfg["device"])
    torch.set_num_threads(4)
    if device.type == "cuda":
        if hasattr(torch.backends.cudnn, "conv"):
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        else:
            torch.backends.cudnn.allow_tf32 = False
        print(torch.cuda.get_device_name(device), flush=True)
    out = Path(cfg["output_dir"])
    store = ResultStore(out / "metrics.partial.jsonl")
    store.path.unlink(missing_ok=True)
    for seed in cfg["seeds"]:
        for foundation in (True, False):
            for name in cfg["foundation"]["regimes"] if foundation else cfg["regimes"]:
                print(
                    f"{time.perf_counter() - start:.1f}s | seed {seed} | {name} | DINO={foundation}",
                    flush=True,
                )
                benchmark_cohort(cfg, name, seed, foundation, device, store)
    from .report_v6 import publish

    publish(cfg, store, out)
    print(f"V6 complete in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/benchmark_v6.yaml")
    run(yaml.safe_load(Path(parser.parse_args().config).read_text()))
