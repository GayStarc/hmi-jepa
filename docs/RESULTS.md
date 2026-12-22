# HMI-JEPA V6 · Measured results

[Project overview](../README.md) · [Run configuration](../configs/benchmark_v6.yaml) · [Statistical checks](../src/hmi_jepa/pipelines/report_v6.py)

**The first action was identical to V4 on all 1,344 matched plans.** The compact V6 controller achieved the highest five-task macro success. Frozen DINOv3 transferred the zero-fork prediction gain more reliably than it transferred control.

All values come from `runs/v6_benchmark/metrics.jsonl`. Seeds 0, 1 and 2 share the same simulator events across methods. Compact RGB uses 64 × 64 inputs. Frozen DINOv3 uses 160 × 160. Both Cube tasks require OGBench MuJoCo. Each cohort has 768 test parents and 64 image goals initially outside tolerance. Means and sample SDs use seeds as replicates. Each macro first averages regimes within a seed.

## Compact control

| Controller | Macro success (%) | First command (%) | Error at commands 1 → 4, in tolerance units |
|---|---:|---:|---|
| V3 HMI readout | 67.708 ± 1.477 | 53.958 | 1.182 → 1.505 → 1.674 → 1.847 |
| V4 Subspace | 81.458 ± 2.526 | 70.729 | 0.854 → 1.234 → 1.364 → 1.517 |
| V5 Precision | 81.146 ± 0.722 | 69.688 | 0.871 → 1.025 → 1.125 → 1.272 |
| V6 Unified | **83.125 ± 1.083** | 70.729 | 0.854 → 1.159 → 1.255 → 1.380 |

V6 gained **1.667 percentage points** over V4 (paired 95% CI −2.241 to +5.574, 2/3 seed wins) and **1.979 points** over V5 (+1.083 to +2.876, 3/3 wins). These exploratory Student intervals have two degrees of freedom and no multiplicity correction. The V4 comparison remains uncertain. V5 led Cube-Gain by 3.646 points and had lower error after the first command. [Per-task results and figure](../README.md#one-controller-across-five-regimes)

## Frozen DINOv3

![Compact and frozen displacement prediction, contact errors and closed-loop control](dinov3_foundation_benchmark.png)

| Frozen transport | Cube-Contact CF R² (%) | Hit → No RMSE (mm) | No → Hit RMSE (mm) | Cube-Gain CF R² (%) |
|---|---:|---:|---:|---:|
| Rigid CWM | −482.186 | 41.192 | 41.735 | −5.263 |
| HMI-0 | −509.070 | 43.288 | 41.525 | −7.395 |
| HMI-Sparse | −117.384 | 24.996 | 28.892 | 35.125 |
| Denoised spatial gate · zero forks | −6.051 | **10.725** | 26.460 | **42.885** |
| V5 mixture · 384 exact pairs | **−6.019** | 10.897 | **26.392** | 42.860 |
| Nearest · 32 logged pairs | −17.255 | 12.656 | 26.458 | 31.264 |
| Nearest · 64 logged pairs | −53.877 | 15.652 | 27.680 | 34.321 |

The transport table shows three-seed means. Both RMSE columns use Cube-Contact. The local summary includes SDs and paired intervals. The spatial gate cut ghost-collision error, yet every frozen method had negative mean contact R². Predicting the test mean had lower squared error. Increasing the zero-reset budget helped Cube-Gain and hurt Cube-Contact. The compact mixture reached 16.181% and 57.644% R² respectively. Input resolution and feature extraction both differ across encoders.

| Frozen controller · success (%) | Cube-Contact | Cube-Gain |
|---|---:|---:|
| INTACT-Direct | 52.083 ± 8.018 | **71.354 ± 3.253** |
| CWM + INTACT | **55.208 ± 3.608** | 63.021 ± 3.932 |
| V6 Unified | 51.042 ± 4.774 | 52.083 ± 7.384 |

The first two actors and the physical displacement probes use factual state supervision. V6 uses feature and action supervision only, including 326 coupled action pairs. The **zero-fork** claim applies to the denoised prediction head. The [patch maps](dinov3_causal_heatmaps.png) use observed token changes and predicted retention without masks, boxes or alternate outcomes. Illustrations use high-motion examples at opposite retention extremes within contact strata. They show the gate's inputs and do not establish object segmentation.

## First eligible goals

![Paired live 256-pixel replays under the same initial state and disturbance](cube_dual_rollout.png)

These are the first eligible seed-0 cases, selected before evaluating any controller. Both policies reached tolerance during each rollout. V6 finished closer to the goal in both examples. Benchmark success counts any hit by command four, so later drift can increase instantaneous error without reducing success. The gold marker appears only in the presentation renders.

## Timing and reproducibility

- The compact V6 B1 mean was **0.560 ms**. The mean of the run-level p95 values was **0.593 ms**. All 15 runs met both limits.
- Frozen V6 averaged **1.709 ms** from GPU-resident RGB and **0.181 ms** from resident CLS and patch tokens. Each of the 78 frozen head measurements averaged under 0.5 ms. Timing includes projection, uses populated recurrent state, and excludes simulator work, rendering and host transfer. CUDA graphs used 24 warmups and 100 synchronized samples on an RTX 4090.
- The official ViT-S/16 retained one parameter fingerprint across all six cohorts and zero trainable backbone parameters. The adapter removes CLS and four registers from the patch grid. PCA fits factual parents only. The release uses FP32 because an FP16 pilot failed the cached-versus-live prediction check.
- [Run both commands](../README.md#reproduce-v6) to regenerate the complete tables, ledger and presentation archive. In the ledger, filter on `meta.group` for prediction, control, example, replay or aggregate records. Aggregates use `seed = -1`. Select `meta.primary` for a single reference per method.
