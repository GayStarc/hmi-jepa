# HMI-JEPA & CF-LeapBench V5

Visual counterfactual prediction and search-free image-goal control for DriftBoat, GainReach, ContactPush and OGBench Cube. The V3.0 report (stored outside the repository at `../main.pdf` relative to the project root) motivates the experiments. This repository runs a smaller, matched comparison of V3, V4 and V5 methods. The [V5 specification](../V5_RESEARCH_AND_UPGRADE_SPEC.md) describes the hypotheses and target outcomes. The benchmark measures them independently.

## Reproduce the V5 comparison

Run at the repository root with the existing CUDA environment. For a fresh environment, install an appropriate PyTorch build and `pip install -e '.[dev,mujoco]'`. The real Cube path was tested with OGBench 1.2.2 and MuJoCo 3.4.0. Linux headless rendering uses EGL by default. Select `require_mujoco: true` under each Cube regime to disallow analytic fallback.

```bash
.venv/bin/pytest -v
.venv/bin/python -W error -m hmi_jepa.eval.physics_diagnostics
.venv/bin/python -m hmi_jepa.pipelines.benchmark_v5
.venv/bin/python -m hmi_jepa.pipelines.make_demo_visuals_v5
```

The default [V5 config](../configs/benchmark_v5.yaml) uses seeds 0, 1 and 2. Each seed covers all five regimes with mandatory MuJoCo for both Cube tasks. Use `--config` for a separate experiment and set its `output_dir` accordingly. All paths below are relative to `runs/v5_benchmark/`. Generated results stay out of git.

| Artifact | Contents |
|---|---|
| `metrics.jsonl` | ResultStore records for individual seeds and paired comparisons. Filter on `seed >= 0` for individual trials. Aggregate records use `seed = -1`, `meta.source_group` and `meta.reference`. Use `meta.primary` to select one reference per method. |
| `summary.md`, `tables.tex` | Means, sample SD, paired changes, two-sided 95% t intervals and win counts. The LaTeX fragment uses `graphicx`. |
| `figures/` | Comparison, budget scaling, belief horizon, first eligible live Cube replay and distractor strip, each as PNG and PDF. |
| `presentation_v5.zip` | All ten figure files, the ledger, both reports, resolved config and the seed-0 replay checkpoint. |
| `cache/` | Reusable non-pickle NPZ cohorts with simulator snapshots. Cache keys include the regime, data config, seed and environment and collection source. Use a fresh directory after changing simulator versions or rendering drivers. |

The default cache uses about 7.4 GiB. The runner fills missing cohorts using three isolated processes. To prepare the cache independently run `.venv/bin/python -m hmi_jepa.pipelines.v5_data`. Timed execution uses CUDA graph replay with resident RGB and caller-owned state. It includes encoding and policy computation. Uploads, simulator steps, visualization and graph capture are excluded. Each graph is checked against eager output. Timing uses 24 warmups and 100 synchronized CUDA event samples per batch size. Disable `eval.cuda_graph` for eager timing.

### V5 components and interpretation

Paths in the following table are relative to `src/hmi_jepa/`.

| Registry key | Implementation and experimental boundary |
|---|---|
| `hmi_moe_v5` | `models/mixture_v5.py` uses four heteroscedastic Gaussian modes around the calibrated denoised anchor. Above dimension six, each rank-one factor uses disjoint input and output supports to preserve both the zero diagonal and rank bound. The inner validation fold fits separate bounded coefficients for each output and branch. The cross-disabled diagnostic removes the fitted cross term at inference without retraining. |
| `subspace_belief_v5` | `models/belief_v5.py` reuses M4's frozen 16D inverse actor. It learns from symmetric fork actions, disturbance consistency, low-signal steps and histories of two observations followed by an action target. The forks-only comparison excludes the extra 560 logged transitions. The observer sees pre-action features, the planner acts from the latest frame, and the caller carries a pair of precision and weighted-sum tensors. Pass `None` for a fresh episode or a Boolean reset mask per batch. No readout enters this path. |
| `d_optimal_active` | `samplers.py` and `pipelines/benchmark_training.py` implement a simulated purchase oracle. The design uses factual images and commands only. Each round refits three bootstrapped heads from already purchased labels. Diversity uses Sherman–Morrison updates and clipped uncertainty. The eight warm-start labels count toward every exact budget. |
| `contrastive_pseudo_fork` | `samplers.py` filters by within-episode time and action separation, ranks by action contrast over latent distance with temporal decay, caps pairs per episode and recomputes similarity weights at each budget. All five sampling strategies train the same V4 mixture without validation to isolate selection. |
| `smooth_monotone_unwarp` | `models/geometry.py` uses a bounded residual logit with a 0.01 margin, a gate capped at 0.98 to preserve tail slope in float32, constrained affine output and bisection inverse. The clipped curve is piecewise smooth. Bounded and raw unwarp share the V4 geometry backbone. Smooth is trained end to end. On both contact tasks `models/world_model.py` also tests masking 25% of current tokens and regressing visible innovations from context and action. |

The shared runner in `pipelines/benchmark_v4.py` evaluates matched policies. `pipelines/benchmark_v5.py` orchestrates the three seeds and `pipelines/report_v5.py` verifies complete cohorts before publication. Macro statistics average regimes within seed, then summarize seeds. Intervals use two degrees of freedom and are exploratory. Raw per-step errors retain scene units. The horizon plot divides each error by its regime tolerance before averaging. Rollouts continue for four commands even after first success. The first eligible seed-0 Cube trial is replayed without outcome-based selection. The distractors illustrate rendering perturbations only.

## Reproduce the archived V4 protocol

Run `.venv/bin/python -m hmi_jepa.pipelines.benchmark_v4` and `.venv/bin/python -m hmi_jepa.pipelines.make_demo_visuals` to regenerate the older experiment. These commands replace V4 outputs by default.

The benchmark reads [configs/benchmark_v4.yaml](../configs/benchmark_v4.yaml). Change the run with `--config` or enable optional policy compilation with `--compile`. The figure command accepts `--run-dir`. The original single-experiment smoke path remains available with `.venv/bin/python -m hmi_jepa.pipelines.train_pipeline --config configs/default.yaml --fast-smoke`.

Generated files live in `runs/v4_benchmark/` and stay out of git. The runner replaces the ledger after all regimes finish. Use a separate output directory to keep a second run.

| Output | Contents |
|---|---|
| `metrics.jsonl` | One ResultStore entry per regime, method and budget, including split sizes, device, physics backend, timing and available contact quadrants |
| `config.yaml` | Resolved experiment configuration |
| `summary.md`, `summary.tex` | Tables regenerated from the ledger. Include the LaTeX fragment with `\input{summary.tex}` |
| `cube_demo.pt` | Policy weights, held-out planning cases, simulator snapshots and hidden disturbances for replay |
| `figures/` | PNG and PDF files for `comparison`, `cube_rollout`, `dynamic_distractors` and `fork_scaling` |

## V4 experimental protocol

- **Cohorts.** Each regime has independent random streams for 3,072 factual samples, 112 persistent episodes, 384 coupled forks and 768 test parents. Parent vectors are checked for cross-split overlap. Exact branches share one disturbance. The 326/58 inner fork split is separate from the test cases. The default is a single-seed, five-regime experiment. It does not reproduce the paper's hardware or sample counts.
- **Visual features.** All arms use the same compact CoordConv encoder with a spatial-moment skip for eight generic RGB responses. JEPA, IDM and regularization train on RGB and actions. A detached ridge readout and factual readout dynamics use physical labels from factual training. The feature actors receive only encoded RGB and logged actions. The Gated, Sparse and Mixture prediction rows use readout coordinates. Their observed residuals use RGB estimates.
- **Prediction.** CF R² is pooled over physical displacement, relative to the test mean. The five targets are boat position, joint angles, block position, cube position and gripper position respectively. The readout scale comes from factual RMS changes. Hit → No is Euclidean displacement RMSE on factual contacts with a non-contact alternative. A negative R² is retained. MuJoCo contact is detected at physics substeps. The analytic fallback uses different physics and is recorded separately.
- **Training.** The main learned heads use physical displacement in the inner validation fold to select a checkpoint. The mixture also fits one constrained shrinkage coefficient per coordinate there. The ledger retains its `unshrunk_cf_r2`. Inference uses the mixture mean by default. MAP routing is available through `inference: map`. No alternative outcome is needed at inference.
- **Fork scaling.** Each budget counts distinct pairs. The active scorer ranks an offline pool from the parent, commands, factual residual and predicted scales. It can see alternate outcomes only for eight charged warm-start labels. Random and active arms share the same initial permutation. All three acquisition arms use the same initialization and training schedule per budget, with no validation pairs. Pseudo-pairs can share a logged transition. They use one fixed disturbance per five-step episode, an initialization per episode and zero branch restores. The exact pool and test data still require resets.
- **Control.** The first command retries the logged event from its parent. Each subsequent command continues from the last frame under the same hidden disturbance. The simulator multiplexes separate trajectories via full snapshots. The first 64 goals initially outside the configured tolerance are shared by all controllers. SR counts reaching the goal on any of four commands. Image targets are actual alternative outcomes. The benchmark also records first-step SR and final error. Recurrent and nonrecurrent readout policies share weights. The EMA history is per trajectory.
- **Timing.** B1 and B64 represent milliseconds per whole batch after warmup. Both include RGB encoding and the selected prediction or actor path. CUDA events synchronize on the target device. CPU runs use a wall clock. Rendering and training are excluded. Latency is sensitive to GPU contention.
- **Demo.** The replay runs the saved CWM-shifted INTACT and V4 subspace policies on live physics with 64×64 policy input and 256×256 presentation rendering. It displays the first eligible case where CWM misses throughout and V4 ends within tolerance, falling back to the first case if none qualify. The goal ring is presentation-only. The distractor strip illustrates independent texture and brightness perturbations and carries no robustness claim.

## V4 components

| Method | Implementation |
|---|---|
| M1 | `models/denoised.py` fits a state-dependent lower envelope of factual variance across reference actions. Excess covariance is divided by total observed variance, sharpened and modulated by predicted token motion. The floor is a proxy that may include action-independent process variance. |
| M2 | `models/denoised.py` implements four zero-initialized correction experts, independent routing, symmetric Gaussian mixture likelihood, mean error and shrinkage. |
| M3 | `samplers.py` and `pipelines/benchmark_data.py` pair local logged observations. Each direction uses its own conditional mean and parent context. |
| M4 | `models/intent.py` learns a 16-dimensional action-aligned projection, contrastive action objective and FiLM-conditioned inverse actor. |
| M5 | `samplers.py` scores epistemic disagreement plus variance mismatch with three bootstrap heads. `models/intent.py` updates an explicit EMA belief. |
| M6 | `models/regularizers.py`, `models/geometry.py` and `models/world_model.py` combine A-JEPA, IDM and a positive-scale inverse sigmoid. Bounded and unwarped variants reuse one trained encoder and refit their heads with identical minibatches. The inverse is exact inside the numerically representable interval. |

Paths in this table are relative to `src/hmi_jepa/`. The seven independent registries are in `registry.py`. The RGB inference boundary in `models/policy.py` supports `torch.export`. A transport consumes an alternative action, while a controller consumes a goal frame. Belief callers carry the returned state and clear it at episode boundaries.
