"""Independent per-process simulators and a non-pickle RGB cohort cache."""

import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
import yaml

from .. import ENV_REGISTRY
from ..envs import StateSnapshot
from . import benchmark_data as data


def cache_path(cfg, name, seed):
    spec = cfg["regimes"][name]
    key = hashlib.sha256(json.dumps([spec, cfg["data"], seed], sort_keys=True).encode())
    envs = Path(__file__).parents[1] / "envs"
    for path in [Path(data.__file__), *sorted(envs.glob("*.py"))]:
        key.update(path.read_bytes())
    return Path(cfg["output_dir"]) / "cache" / f"{name}-{seed}-{key.hexdigest()[:12]}.npz"


def collect(cfg, name, seed):
    dest = cache_path(cfg, name, seed)
    torch.set_num_threads(1)
    spec = cfg["regimes"][name]
    env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
    try:
        if env.verify_exact_restoration(4, seed) != 0:
            raise RuntimeError("Non-exact snapshot replay")
        *splits, split = data.collect_splits(env, cfg["data"], seed, "cpu")
        arrays = dict(split=split, backend=getattr(env, "backend", "analytic_2d"))
        for k, cohort in enumerate(splits):
            for field in fields(cohort):
                value = getattr(cohort, field.name)
                if field.name == "snapshots":
                    arrays[f"{k}_snapshots"] = np.stack([s.state for s in value])
                    if arrays["backend"] == "mujoco":
                        arrays[f"{k}_integration"] = np.stack([s.meta["integration"] for s in value])
                else:
                    arrays[f"{k}_{field.name}"] = np.asarray(value)
        tmp = dest.with_suffix(".partial.npz")
        np.savez(tmp, **arrays)
        tmp.replace(dest)
        print(f"Cached {name} seed {seed} ({arrays['backend']})", flush=True)
    finally:
        if hasattr(env, "close"):
            env.close()


def prepare(cfg):
    jobs = [
        (cfg, name, seed)
        for name in cfg["regimes"]
        for seed in cfg["seeds"]
        if not cache_path(cfg, name, seed).exists()
    ]
    if not jobs:
        return
    (Path(cfg["output_dir"]) / "cache").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(cfg["cache_workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(collect, *job) for job in jobs]
        for f in futures:
            f.result()


def load(cfg, name, device, backend):
    cohorts = []
    with np.load(cache_path(cfg, name, cfg["seed"]), allow_pickle=False) as saved:
        if str(saved["backend"]) != backend:
            raise ValueError("Cached and live backend differ")
        for k, cls in enumerate((data.Transitions, data.Transitions, data.Queries, data.Queries)):
            values = {}
            for field in fields(cls):
                value = saved[f"{k}_{field.name}"]
                if field.name == "snapshots":
                    integration = saved[f"{k}_integration"] if backend == "mujoco" else None
                    value = [
                        StateSnapshot(state, {} if integration is None else {"integration": integration[i]})
                        for i, state in enumerate(value)
                    ]
                elif field.type == torch.Tensor:
                    value = torch.from_numpy(value).to(device)
                    if value.ndim == 4:
                        value = value.contiguous(memory_format=torch.channels_last)
                values[field.name] = value
            cohorts.append(cls(**values))
        return (*cohorts, int(saved["split"]))


if __name__ == "__main__":
    start = time.perf_counter()
    prepare(yaml.safe_load(Path("configs/benchmark_v5.yaml").read_text()))
    print(f"Preparation took {time.perf_counter() - start:.1f}s")
