# HMI-JEPA & CF-LeapBench · V6

**What would have moved if the robot had taken a different action?** HMI-JEPA uses one observed transition to predict an alternative outcome and plan toward an image goal. CF-LeapBench tests whether the prediction survives changes in contact, actuator gain and local currents.

[Results and live replays](docs/RESULTS.md) · [Experiment config](configs/benchmark_v6.yaml) · [V6 specification](V6_PACKAGED_UPGRADE_SPEC.md) · [V4 and V5 protocols](docs/LEGACY.md)

![Frozen DINOv3 patch motion, predicted retention and physical error on a missed contact and a preserved contact](docs/dinov3_causal_heatmaps.png)

In the OGBench Cube-Contact MuJoCo simulation, the zero-fork spatial gate reduced **Hit → No RMSE from 41.192 ± 1.680 to 10.725 ± 2.103 mm** on frozen DINOv3 (three-seed mean ± SD). The maps show 10 × 10 patch measurements over live 256 × 256 renders. The two examples illustrate low and high predicted retention. The reported RMSE pools all Hit → No events within each seed.

## One controller across five regimes

[V6 Unified](src/hmi_jepa/models/unified_v6.py) keeps the complete V4 Subspace actor for the first command. It then uses action-conditioned disturbance estimates, learned spatial forgetting and a correction weighted by accumulated precision. The caller owns and resets the belief. The feature controller uses RGB and actions throughout training and deployment.

| Compact RGB · success by command four (%) | V3 HMI readout | V4 Subspace | V5 Precision | V6 Unified |
|---|---:|---:|---:|---:|
| DriftBoat | 79.167 | 76.042 | 70.833 | 76.042 |
| GainReach | 70.312 | 77.604 | 82.812 | **83.333** |
| ContactPush | 51.562 | **96.354** | 90.104 | **96.354** |
| Cube-Contact | 61.458 | 77.604 | 77.604 | **79.167** |
| Cube-Gain | 76.042 | 79.688 | **84.375** | 80.729 |
| **Macro mean ± SD** | 67.708 ± 1.477 | 81.458 ± 2.526 | 81.146 ± 0.722 | **83.125 ± 1.083** |

Three paired seeds, 64 initially unsolved goals per task and seed, four commands each. All baselines were refit in V6. V6 had the highest macro success and matched V4's first action exactly across both encoders. V5 retained the lowest error at commands 2–4. The 84–88% macro target remains open.

![Compact success by regime, success versus CUDA graph latency, and normalized error over four commands](docs/unified_v6_control.png)

The compact V6 policy averaged **0.560 ms** per B1 inference on an RTX 4090. [Frozen DINOv3](src/hmi_jepa/models/dinov3_adapter.py) required **1.709 ms** for the full V6 policy, including **0.181 ms** for the plug-in. Frozen features helped suppress spurious motion but yielded weaker control than the compact encoder. [See the full comparison, uncertainty and limitations](docs/RESULTS.md).

## Reproduce V6

Use a CUDA-enabled PyTorch installation. The reference run used PyTorch 2.14.1+cu130 and Transformers 5.20.2. Install the optional dependencies in a fresh environment with `python -m pip install -e '.[dev,mujoco,foundation]'`. Both 3D regimes require MuJoCo. Headless Linux uses EGL.

Place the official `facebook/dinov3-vits16-pretrain-lvd1689m` model and configuration in the local directory specified by `foundation.kwargs.checkpoint` in [benchmark_v6.yaml](configs/benchmark_v6.yaml). The reference path is under `/home/ubuntu/.cache/`. On another machine, set this field to your model directory or remove it to use `~/.cache/dinov3-vits16-pretrain-lvd1689m`. The adapter loads local files only. Weights are excluded from the repository.

```bash
.venv/bin/pytest -v
.venv/bin/python -m hmi_jepa.pipelines.benchmark_v6
.venv/bin/python -m hmi_jepa.pipelines.make_demo_visuals_v6 --sync-docs
```

The [benchmark](src/hmi_jepa/pipelines/benchmark_v6.py) writes to `runs/v6_benchmark/`. Generated runs and the ZIP stay local. Git tracks the results page and four PNGs. Matching V5 compact cohorts can be read from disk. Missing cohorts are collected under V6. Allow roughly 27 GiB for a fresh RGB cache. The [visual generator](src/hmi_jepa/pipelines/make_demo_visuals_v6.py) verifies the paired statistics and replays saved snapshots. Omit `--sync-docs` to leave the tracked PNGs unchanged.

| Local output | Contents |
|---|---|
| `metrics.jsonl` | Individual seed measurements, illustrative events, first-eligible replays and paired aggregates |
| `summary.md` · `tables.tex` | Means, sample SDs, paired differences, 95% intervals and win counts. The LaTeX fragment uses `graphicx`. |
| `figures/` · `presentation_v6.zip` | Four PNG/PDF pairs, plus the results, config and replay inputs in the archive |

The [tests](tests/test_v6_unified_and_dinov3.py) cover exact anchoring, reset isolation, gain recovery, label leakage, frozen tokens, matched simulator data, CUDA graphs and `torch.export`. The [legacy guide](docs/LEGACY.md) retains the earlier ablation and training commands.
