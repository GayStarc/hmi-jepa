"""Matched compact V7 benchmark. Run one task/seed per worker, then publish."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from .. import CONTROLLER_REGISTRY, ENV_REGISTRY
from ..eval import ResultRecord, ResultStore, compute_cf_r2
from ..models import CounterfactualPolicy
from ..samplers import assert_disjoint_parents
from . import v5_data
from .benchmark_training import (
    build_actor, build_head, calibrate_gate, calibrate_world, encode_queries,
    fit_head, predict, train_actor, train_precision, train_world, update,
)
from .benchmark_v6 import CWM, DENOISED, DIRECT, M4, MIXTURE, V6
from .rollouts import plan_data, plan_indices, rollout
from .simulator_pool import SimulatorPool
from .train_pipeline import resolve_device
from .v6_training import train_unified


class CEMPolicy(CounterfactualPolicy):
    """Recompute the visual residual on the last transition, plan from current RGB."""

    def __init__(self, wm, options, reuse):
        planner = CONTROLLER_REGISTRY.build("cem", action_dim=wm.action_dim, **options)
        super().__init__(wm, controller=planner, readout_mode="readout")
        self.reuse = reuse

    def forward(self, parent, action, observed, query, belief=None, reset=None, replan=False):
        wm = self.world
        if self.reuse:
            z, obs, goal = wm.encode(torch.cat((parent, observed, query))).chunk(3)
            residual = wm.probe_readout(obs) - wm.predict_readout_from_latent(z, action)[0]
            start = obs if replan else z
        else:
            start, goal = wm.encode(torch.cat((observed if replan else parent, query))).chunk(2)
            residual = None

        def score(actions):
            b, n, _ = actions.shape
            repeated = start[:, None].expand(-1, n, -1).reshape(b * n, -1)
            mu = wm.predict_readout_from_latent(repeated, actions.flatten(0, 1))[0].view(b, n, -1)
            return mu if residual is None else mu + residual[:, None]

        return self.controller.plan(wm.probe_readout(goal), score, action.device)


@torch.no_grad()
def cf_metrics(pred, initial, scale, test, spec):
    delta = ((pred - initial) * scale).cpu().numpy()
    err = delta - (test.target - test.states)
    region = slice(*spec["target"])
    ghost = test.contacts[:, 0] & ~test.contacts[:, 1]
    values = dict(cf_r2=compute_cf_r2(delta[:, region], (test.target - test.states)[:, region]),
                  hit_to_no_n=int(ghost.sum()))
    if ghost.any():
        values["hit_to_no_rmse"] = float(np.sqrt(np.mean((err[ghost, region] ** 2).sum(1))))
    if "ee_tolerance" in spec:
        bit = (test.states[:, 3] + delta[:, 3]) >= 0.5
        values.update(button_accuracy_pct=float(100 * (bit == test.target[:, 3]).mean()),
                      toggle_pct=float(100 * (bit != test.states[:, 3]).mean()),
                      ee_error_mm=float(1000 * np.linalg.norm(err[:, :3], axis=1).mean()))
    return values


def control_metrics(trace, plan, spec):
    states = np.stack(trace)
    if not np.isfinite(states).all():
        raise FloatingPointError("Invalid rollout")
    diff = states - plan["target"]
    error = np.linalg.norm(diff[:, :, slice(*spec["target"])], axis=2)
    normalized = error / spec["tolerance"]
    values = dict(episodes=states.shape[1])
    if "ee_tolerance" in spec:
        ee = np.linalg.norm(diff[:, :, :3], axis=2)
        normalized = np.maximum(normalized, ee / spec["ee_tolerance"])
        previous = np.stack([s.state for s in plan["snapshots"]])[:, 3]
        for t, current in enumerate(states[:, :, 3], 1):
            values[f"button_accuracy_pct_t{t}"] = float(100 * (error[t-1] == 0).mean())
            values[f"toggle_pct_t{t}"] = float(100 * (current != previous).mean())
            values[f"ee_error_mm_t{t}"] = float(1000 * ee[t-1].mean())
            previous = current
    for t, step in enumerate(normalized, 1):
        values[f"normalized_t{t}"] = float(step.mean())
        values[f"error_t{t}"] = float(error[t-1].mean())
    values.update(success_pct=float(100 * (normalized.min(0) <= 1).mean()),
                  first_step_pct=float(100 * (normalized[0] <= 1).mean()))
    return values


def factual_actor(cfg, wm, cache):
    actor = build_actor(cfg, wm, DIRECT, "readout")
    z, action, following, _ = cache
    x, y = wm.probe_readout(z), wm.probe_readout(following)
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg["train"]["lr"])
    for _ in range(cfg["train"]["actor_steps"]):
        i = torch.randint(len(x), (cfg["train"]["batch"],), device=x.device)
        update(opt, actor.factual_loss(x[i], y[i], action[i]))
    return actor.eval().requires_grad_(False)


def evaluate(cfg, name, env, cohorts, store, simulator_pool=None):
    factual, logs, pool, test, split = cohorts
    spec, seed, ev = cfg["regimes"][name], cfg["seed"], cfg["eval"]
    device = factual.action.device
    assert_disjoint_parents(factual=factual.states, logs=logs.states, train=pool.states[:split],
                            val=pool.states[split:], test=test.states)
    indices = plan_indices(test, spec, ev["plans"])
    if len(indices) != ev["plans"]:
        raise ValueError(f"Insufficient eligible goals: {len(indices)}")
    plan = plan_data(test, indices)
    inputs = tuple(plan[k] for k in ("parent", "action", "observed", "goal"))
    meta = dict(backend=getattr(env, "backend", "analytic_2d"), plans=indices.tolist(),
                hit_train=float(pool.contacts[:split].mean()), hit_val=float(pool.contacts[split:].mean()),
                hit_test=float(test.contacts.mean()), split=split, parent_overlap=0,
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                torch=str(torch.__version__), visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
                timing="cuda_event_eager" if device.type == "cuda" else "perf_counter_eager",
                latency_iters=ev["latency_iters"], horizon=ev["horizon"], tolerance=spec["tolerance"])
    if ev["compile"]:
        raise ValueError("V7 compares all controllers under synchronized eager execution")

    def record(group, label, metrics, transport="none", controller="none", mode="readout", forks=0):
        row = ResultRecord(
            f"{name}-{group}-{label}-s{seed}", env.name, name, cfg["encoder"]["name"],
            reg, transport, controller, mode, seed, metrics,
            dict(meta, group=group, label=label, forks=forks,
                 candidates=cfg["cem"]["n_iters"] * cfg["cem"]["pop_size"] if controller == "cem" else 0),
        )
        store.append(row)
        print(name, seed, group, label, metrics, flush=True)

    @torch.inference_mode()
    def control(label, key, actor, mode="readout", transport="none", anchor=None):
        cem = key == "cem"
        policy = actor if cem else CounterfactualPolicy(wm, controller=actor, readout_mode=mode)
        policy.eval()
        torch.manual_seed(seed)
        trace = []
        rollout(env, policy, plan, spec, ev["horizon"], state_trace=trace, simulator_pool=simulator_pool)
        metrics = control_metrics(trace, plan, spec)
        args = inputs
        if key == V6:
            first, history = policy(*inputs)
            baseline = anchor(*inputs)
            if not torch.equal(first, baseline):
                raise AssertionError("Unified first action departed from M4")
            metrics["first_action_max_abs"] = float((first - baseline).abs().max())
            args = (*inputs, history, torch.zeros(len(first), device=device, dtype=torch.bool))
        metrics.update(policy.benchmark(args, n_iters=ev["latency_iters"], replan=key == V6))
        # V6 graph validation requires deterministic outputs. CEM samples fresh
        # populations on every call, so compare all methods in eager and also
        # record graph replay for deterministic direct policies.
        if ev["cuda_graph"] and device.type == "cuda" and not cem:
            graph = policy.benchmark(args, n_iters=ev["latency_iters"], replan=key == V6, cuda_graph=True)
            metrics.update({"graph_" + k: v for k, v in graph.items()})
        record("control", label, metrics, transport, key, mode, split if key in (M4, V6) else 0)
        return policy

    for reg, labels in [
        ("sigreg", ["LeWM", "CWM"]), ("fork_lookback", ["Fork-JEPA"]),
        ("a_jepa", ["A-JEPA"]), ("a_jepa", ["A-JEPA+Unwarp"]), ("sigreg_idm", ["A2-JEPA"]),
    ]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        base = reg == "sigreg_idm"
        settings = cfg if base else dict(cfg, regularizer=dict(name=reg, kwargs=cfg["baselines"][reg]))
        print(name, seed, "training", labels, flush=True)
        world = train_world(settings, env, factual, geometry=labels == ["A-JEPA+Unwarp"])
        wm, cache, scale = calibrate_world(settings, world, factual)
        testing = encode_queries(wm, test)
        initial = wm.probe_readout(testing.z)
        rigid = build_head(cfg, "rigid_cwm", wm, cache[-1].shape[1])
        for label in labels:
            reuse = label != "LeWM"
            pred = predict(rigid, testing)[0] if reuse else testing.mb
            transport = "rigid_cwm" if reuse else "none"
            record("prediction", label, cf_metrics(pred, initial, scale, test, spec), transport)
            if reg != "a_jepa":
                control(label, "cem", CEMPolicy(wm, cfg["cem"], reuse), transport=transport)
        if not base:
            continue
        exact = encode_queries(wm, pool)
        gate = calibrate_gate(cfg, wm, cache)
        mixture = build_head(cfg, MIXTURE, wm, cache[-1].shape[1])
        mixture.load_state_dict(gate.state_dict(), strict=False)
        mixture.spatial.requires_grad_(False)
        delta = torch.as_tensor(pool.target[split:] - pool.states[split:], device=device, dtype=scale.dtype)
        target = wm.probe_readout(exact.z[split:]) + delta / scale
        fit_head(mixture, exact[:split], cfg["train"], exact[split:], target)
        for key, label, head in [(DENOISED, "HMI-0 (Denoised Spatial)", gate), (MIXTURE, "HMI-JEPA", mixture)]:
            with torch.no_grad():
                pred = predict(head, testing)[0]
            record("prediction", label, cf_metrics(pred, initial, scale, test, spec), key,
                   forks=len(pool.a) if key == MIXTURE else 0)

        torch.manual_seed(seed)
        direct = factual_actor(cfg, wm, cache)
        cwm = build_actor(cfg, wm, CWM, "readout")
        cwm.actor = direct
        control("INTACT", DIRECT, direct)
        control(CWM, CWM, cwm)
        feat = encode_queries(wm, pool, "feat")[:split]
        torch.manual_seed(seed)
        m4 = train_actor(cfg, wm, M4, "feat", cache, feat)
        torch.manual_seed(seed)
        precision = train_precision(cfg, wm, m4, feat, logs)
        torch.manual_seed(seed)
        unified = train_unified(cfg, wm, m4, precision, feat, logs)
        anchor = control(M4, M4, m4, "feat")
        control("HMI-JEPA", V6, unified, "feat", anchor=anchor)


def run_job(cfg, name, seed):
    cfg = dict(cfg, seed=seed)
    torch.set_num_threads(2)
    device = resolve_device(cfg["device"])
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    spec = cfg["regimes"][name]
    env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
    path = Path(cfg["output_dir"]) / "jobs" / f"{name}-{seed}.jsonl"
    store = ResultStore(path.with_suffix(".partial"))
    store.path.unlink(missing_ok=True)
    try:
        backend = getattr(env, "backend", "analytic_2d")
        if name in ("cube_push", "scene_drawer", "scene_button") and backend != "mujoco":
            raise RuntimeError("Expected native MuJoCo")
        cohorts = v5_data.load(cfg, name, device, backend)
        workers = cfg.get("rollout_workers", 0) if backend == "mujoco" else 0
        with SimulatorPool(spec, workers) if workers else nullcontext() as pool:
            evaluate(cfg, name, env, cohorts, store, pool)
        store.path.replace(path)
    finally:
        if hasattr(env, "close"):
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/benchmark_v7.yaml")
    parser.add_argument("--job", nargs=2, metavar=("TASK", "SEED"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.job:
        run_job(cfg, args.job[0], int(args.job[1]))
    elif args.prepare:
        v5_data.prepare(cfg)
    else:
        if not args.publish:
            v5_data.prepare(cfg)
            for name in cfg["regimes"]:
                for seed in cfg["seeds"]:
                    run_job(cfg, name, seed)
        from .report_v7 import publish
        publish(cfg)
