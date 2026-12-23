# HMI-JEPA & CF-LeapBench · V7 Unified (Paper + Codebase + Presentation Pack)

**Hindsight Mental-Model Imagination JEPA (`HMI-JEPA`)** addresses *non-smooth counterfactual reasoning and closed-loop visual control* for JEPA world models under physical discontinuities (contact switches, motor gain faults, wall reflections, articulated drawers, and tactile lock buttons).

**Final Paper & Presentation Handoff:**
- **Paper PDF & LaTeX:** [`report/main.pdf`](report/main.pdf) · [`report/main.tex`](report/main.tex) · [`report/figures/`](report/figures/)
- **Unified 6-Task V7 Results:** [`docs/v7_unified/summary.md`](docs/v7_unified/summary.md) · [`tables.tex`](docs/v7_unified/tables.tex) · [`metrics.jsonl`](docs/v7_unified/metrics.jsonl) · [`configs/benchmark_v7.yaml`](configs/benchmark_v7.yaml)
- **Presentation Demo Videos (`docs/videos/`):**
  - **90s Full Showcase Reel:** [`00_presentation_reel.mp4`](docs/videos/00_presentation_reel.mp4) · [`Storyboard PNG`](docs/videos/00_presentation_reel.png)
  - **2D Scenarios:** [`DriftBoat`](docs/videos/01_what_is_counterfactual_driftboat.mp4) · [`GainReach`](docs/videos/02_gain_fault_failure_and_planning.mp4) · [`ContactPush`](docs/videos/03_contact_ghost_collision_and_push.mp4) · [`WallBounce`](docs/videos/04_wall_bounce_reflection.mp4)
  - **3D MuJoCo UR5e Manipulation:** [`Cube-Push`](docs/videos/05_ogbench_cube_3d_robot.mp4) · [`Scene-Drawer`](docs/videos/06_ogbench_scene_drawer.mp4) ([GIF](docs/videos/06_ogbench_scene_drawer.gif)) · [`Scene-Button`](docs/videos/07_ogbench_scene_button.mp4) ([GIF](docs/videos/07_ogbench_scene_button.gif))
- **Frozen DINOv3 Results & Visuals:** [`docs/RESULTS.md`](docs/RESULTS.md) · [`docs/dinov3_causal_heatmaps.png`](docs/dinov3_causal_heatmaps.png) · [`docs/benchmark_v7.md`](docs/benchmark_v7.md)

---

## Finalized Method Naming (Paper & Slides Alignment)

| Paper / Slide Name | Code Module | Role |
|---|---|---|
| **Static-Region Filter** | `models/denoised.py` (`DenoisedHMI0` + `SpatialResidualGate`) & `models/dinov3_adapter.py` | Zero-fork excess-variance + spatial patch motion filter (supports compact encoders & frozen **DINOv3** patch tokens; cuts 3D ghost RMSE `41.2 → 10.7 mm` at `+0.18 ms`) |
| **Physical Error Adaptation** | `models/mixture_v5.py` (`CrossChannelMixture`) & `samplers.py` | 4-mode cross-channel residual transport head adapting observed errors across actions and objects (supports sparse or zero-reset forks) |
| **Online Hindsight Policy** | `models/unified_v6.py` (`UnifiedHMI`) & `models/belief_v5.py` | Pure-visual 16D controllable subspace + action-conditioned multi-step precision belief with learned spatial forgetting (`0` candidates, `0` state probes, `0.70 ms`) |

---

## Unified V7 Six-Task Results (`CF-LeapBench`, 3 Paired Seeds on 4×PPU)

Three 2D physics tasks (`GainReach`, `ContactPush`, `WallBounce`) paired with three real 3D MuJoCo UR5e robotic manipulation skills from `OGBench` (`Cube-Push`, `Scene-Drawer`, `Scene-Button`). See [`docs/v7_unified/summary.md`](docs/v7_unified/summary.md) for full mean ± SD, ghost RMSE, and per-step normalized errors.

### 1. Counterfactual Prediction (CF R² % ↑) — 6/6 SOTA

| Method | GainReach | ContactPush | WallBounce | **2D Avg** | Cube-Push | Scene-Drawer | Scene-Button | **3D Avg** | **All 6 Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LeWM` | 46.0 | 37.0 | 75.3 | 52.8 | 19.7 | 33.7 | 43.8 | 32.4 | 42.6 |
| `CWM` | −20.4 | −11.9 | 86.8 | 18.2 | −109.7 | 39.1 | 26.6 | −14.7 | 1.8 |
| `Fork-JEPA` | −20.5 | −11.5 | 86.8 | 18.3 | −110.8 | 39.4 | 26.5 | −15.0 | 1.6 |
| `A²-JEPA` | −19.9 | −12.3 | 86.6 | 18.2 | −106.4 | 42.5 | 27.3 | −12.2 | 3.0 |
| **`HMI-JEPA` (Ours)** | **65.1** | **40.8** | **89.5** | **65.1** | **21.3** | **61.3** | **57.9** | **46.8** | **56.0** |

### 2. Multi-Step Goal-Image Closed-Loop Control (4-Step SR %, Step-1 SR %, Latency ↓)

| Method | GainReach | ContactPush | WallBounce | Cube-Push | Scene-Drawer | Scene-Button | **Mean SR %** | **Step-1 SR %** | **Latency (ms) ↓** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LeWM` | 58.3 | 42.7 | 41.2 | 49.5 | 61.5 | 72.4 | 54.3 | 46.4 | 2.96 |
| `CWM` | 53.1 | 43.2 | 96.4 | 64.1 | 81.8 | 93.8 | 72.1 | 62.0 | 3.37 |
| `Fork-JEPA` | 49.0 | 44.8 | 96.4 | 60.9 | 81.8 | **95.8** | 71.4 | 60.5 | 3.38 |
| `A²-JEPA` | 50.5 | 46.9 | 95.3 | 61.5 | **83.9** | 94.8 | 72.1 | 62.1 | 3.07 |
| `INTACT` | 68.8 | 42.7 | 48.4 | 51.0 | 65.1 | 59.4 | 55.9 | 44.7 | **0.47** |
| **`HMI-JEPA` (Ours)** | **81.3** | **93.2** | **96.9** | **70.8** | 77.6 | 89.6 | **84.9** | **76.7** | 0.70 |

---

## Frozen DINOv3 Visual Proof (V6 Companion Study, RTX 4090)

![Frozen DINOv3 patch motion, predicted retention and physical error on a missed contact and a preserved contact](docs/dinov3_causal_heatmaps.png)

In the OGBench `Cube-Contact` MuJoCo simulation, our zero-fork **Static-Region Filter** reduced **Hit → No RMSE from 41.192 ± 1.680 to 10.725 ± 2.103 mm** on frozen DINOv3 (`+0.181 ms` plug-in overhead, `1.709 ms` end-to-end) without boxes, masks, or backbone fine-tuning. See [`docs/RESULTS.md`](docs/RESULTS.md) for the full compact vs. frozen DINOv3 breakdown and [`docs/unified_v6_control.png`](docs/unified_v6_control.png) / [`docs/cube_dual_rollout.png`](docs/cube_dual_rollout.png).

---

## Reproduce V7 & V6

Install with `python -m pip install -e '.[dev,mujoco,foundation]'` (set `MUJOCO_GL=osmesa` or `egl` for headless Linux rendering).

```bash
# Unit, exact-replay, and anti-leakage tests (109 passed on MuJoCo/PPU host)
pytest -v

# Unified V7 six-task benchmark (4-GPU/PPU parallel launcher)
bash scripts/run_v7_ppu.sh

# V6 frozen DINOv3 & 5-regime RTX 4090 benchmark + visual showcase
python -m hmi_jepa.pipelines.benchmark_v6
python -m hmi_jepa.pipelines.make_demo_visuals_v6 --sync-docs
```

Legacy V4/V5 protocols and ablation commands remain documented in [`docs/LEGACY.md`](docs/LEGACY.md).
