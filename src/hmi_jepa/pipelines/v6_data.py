"""Matched high-resolution MuJoCo renders and compact RGB cohorts."""

from copy import deepcopy
from pathlib import Path
import time

import yaml

from . import v5_data


def foundation_config(cfg):
    high = deepcopy(cfg)
    section = high["foundation"]
    high["encoder"] = dict(name=section["name"], kwargs=section["kwargs"])
    high["regimes"] = {k: high["regimes"][k] for k in section["regimes"]}
    for spec in high["regimes"].values():
        spec["kwargs"]["image_size"] = section["kwargs"]["image_size"]
        spec["kwargs"]["require_mujoco"] = True
    return high


def compact_source(cfg, name, seed):
    # Read existing immutable cohorts only if the content-derived key matches.
    old = dict(cfg, output_dir="runs/v5_benchmark")
    return old if v5_data.cache_path(old, name, seed).is_file() else cfg


def prepare(cfg):
    if Path(cfg["output_dir"]).resolve() in [Path(f"runs/v{i}_benchmark").resolve() for i in (4, 5)]:
        raise ValueError("Use a distinct V6 directory")
    v5_data.prepare(foundation_config(cfg))
    for name in cfg["regimes"]:
        for seed in cfg["seeds"]:
            if not v5_data.cache_path(compact_source(cfg, name, seed), name, seed).exists():
                v5_data.collect(cfg, name, seed)


if __name__ == "__main__":
    start = time.perf_counter()
    prepare(yaml.safe_load(Path("configs/benchmark_v6.yaml").read_text()))
    print(f"V6 cohort preparation took {time.perf_counter() - start:.1f}s")
