"""Three-seed paired benchmark on cached RGB with live closed-loop simulation."""

import argparse
from pathlib import Path
import time

import torch
import yaml

from ..eval import ResultStore
from . import v5_data
from .benchmark_v4 import run_regime
from .train_pipeline import resolve_device


def run(cfg):
    started = time.perf_counter()
    out = Path(cfg["output_dir"])
    if out.resolve() == Path("runs/v4_benchmark").resolve():
        raise ValueError("V5 needs a separate output directory")
    if len(set(cfg["seeds"])) != 3 or len(cfg["seeds"]) != 3:
        raise ValueError("Specify exactly three distinct paired seeds")
    v5_data.prepare(cfg)
    device = resolve_device(cfg["device"])
    torch.set_num_threads(4)
    if device.type == "cuda":
        if hasattr(torch.backends.cudnn, "conv"):
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        else:
            torch.backends.cudnn.allow_tf32 = False
        print(torch.cuda.get_device_name(device), flush=True)
    store = ResultStore(out / "metrics.partial.jsonl")
    store.path.unlink(missing_ok=True)
    for seed in cfg["seeds"]:
        for name in cfg["regimes"]:
            print(f"Seed {seed} | {time.perf_counter() - started:.1f}s elapsed", flush=True)
            run_regime(dict(cfg, seed=seed), name, device, store, out, cohort_loader=v5_data.load)
    from .report_v5 import publish

    publish(cfg, store, out)
    print(f"Saved {out} in {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/benchmark_v5.yaml")
    args = parser.parse_args()
    run(yaml.safe_load(Path(args.config).read_text()))
