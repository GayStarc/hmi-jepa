# HMI-JEPA V5 Research Survey & Method Upgrade Specification

This specification synthesizes late-2025/2026 counterfactual world-model literature with a line-level root-cause audit of HMI-JEPA V4 (`commit 08c68d6`), defining **five targeted V5 breakthroughs** (V5-1 through V5-5) plus **multi-seed statistical rigor** (V5-6) to push performance and scientific depth for the CV Project Presentation.

---

## 1. Related Work Synthesis (2025–2026 Frontier)

1. **Counterfactual & Causal JEPA Representations**:
   - **CWM** (Balestriero, LeCun & Varaku, Nov 2026, arXiv:2611.24778): Residual reuse under smooth additive physics (*natura non facit saltus*); breaks under physical leaps, contacts, and gain flips.
   - **Causal-JEPA / C-JEPA** (Nam et al., ICML 2026): Object/entity-level latent masking induces interaction-dependent causal dynamics rather than trivial self-dynamics shortcuts, boosting counterfactual visual reasoning and manipulation efficiency.
   - **CI-JEPA** (Oct 2026): Tracks intervention shifts $\Delta Z = Z_{\text{CF}} - Z$ in JEPA latent spaces to separate semantic/causal interventions from sensory nuisances.
   - **CLWM** (Zhou & Zhang, Sep 2026): Diagnoses *counterfactual collapse* under partial observability and combines recurrent belief-state encoders with contrastive counterfactual objectives.
2. **Test-Time & In-Context Latent Disturbance Adaptation**:
   - **T2-Z** (Zhou et al., Oct 2026): Infers a compact action-invariant environment latent from 1–2 test-time trajectories while keeping the world model frozen.
   - **sft-JEPA** (2026) & **HATTA** (2026): Explicitly separates action-shared offsets from action-dependent dynamics shifts via fast/slow timescales and pre-outcome context.
   - **RoboTTT** (2026): Scales in-context visuomotor history to implicitly perform online system identification of friction/payload/gain shifts without weight updates.
3. **Contact-Rich Heteroscedastic & Multimodal Dynamics**:
   - **LAFM / Contact-WAM / VT-WAM** (2026): Highlights that contact-rich manipulation requires mode-conditioned heteroscedastic scales and cross-entity interaction coupling rather than fixed isotropic point MSE.
4. **Diversity-Aware Active Experimental Design for Regression World Models**:
   - **BADGE** (Ash et al.), **BatchBALD**, and **D-Optimal / Leverage Score Regression Design** (2024–2026): Pure greedy epistemic uncertainty sampling fails on small-budget regression under covariate shift by clustering on high-noise boundary outliers ("aleatoric traps"). Combining bounded uncertainty with **D-optimal / $k$-center diversity** and sequential refitting prevents covariate-shift collapse.

---

## 2. Forensic Audit of V4 Mixed Findings (Exact Code Root Causes)

| V4 Weakness (from `runs/v4_benchmark/summary.md`) | Exact Code Root Cause | V5 Solution |
| :--- | :--- | :--- |
| **M2 `MixtureTransport` shrunk 100% back to M1 on `ContactPush` (42.05% == 42.05%) and trailed M1 on `Cube-Contact` (16.48% < 19.36%)** | `src/hmi_jepa/models/denoised.py:156` only computes `diag * r_t + nonlinear` — it **omitted the off-diagonal cross-channel linear matrix $\mathbf{A}_{\psi,m}(c) r_t$** (Theorem 1's $K^\star_{OA} \neq 0$ for `No->Hit`) and used a fixed isotropic `mode_std = 0.45`. | **V5-1**: Restore per-mode zero-diagonal cross-channel transport $\mathbf{A}_{\psi,m}(c) r_t$ + learned bounded per-mode scale $\sigma_m(c)$ + per-branch validation shrinkage. |
| **M5 `Belief` dropped to 68.13% Macro SR (and hurt `GainReach`: 68.75% → 60.94%) vs M4 `Subspace` 83.75%** | `src/hmi_jepa/models/intent.py:65` & `benchmark_v4.py:244`: (1) ran in `readout` space instead of 16D `Subspace`; (2) copied 1-step weights without multi-step training; (3) **Physics bug**: EMA over raw residuals `0.55 * r_{t-1} + 0.45 * r_t` **cancels out multiplicative gain faults** when actions flip sign ($a_{t-1} = +1, a_t = -1$), and uninformative `No->No` steps dilute prior contact residuals! | **V5-2**: Build **Action-Conditioned Precision-Weighted Bayesian Subspace Belief** (`AmortizedT2ZSubspaceController`) directly on M4's 16D label-free subspace, with CLWM/T2-Z disturbance-invariance loss. |
| **M5 `Active Ensemble` underperformed `Random Exact` at all budgets and crashed on `Cube-Contact` at P=64 (-59.98%)** | `benchmark_training.py:219`: one-shot greedy Top-K sorting from an 8-sample warm-start ensemble with **zero diversity constraint** and uncapped high-noise outliers → severe covariate shift / aleatoric trap. | **V5-3**: **Multi-Round Uncertainty-Weighted D-Optimal (Sherman-Morrison) Diversity Sampler** with quantile-clipped epistemic scores in factual-only context space. |
| **M3 `Zero-Reset Pseudo-Forks` peaked at P=32 (43.30%) then degraded at P=128 on `DriftBoat` (-10.4 pts) & `GainReach` (-15.9 pts)** | `src/hmi_jepa/samplers.py:50`: sorted solely by latent distance `dist(z_i, z_j)`. Larger budgets admit low-action-contrast pairs ($a_i \approx a_j$, zero causal excitation per Prop. 2) and distant states under fixed `bandwidth=0.7`. | **V5-4**: **Action-Contrastive Propensity-Weighted Pseudo-Fork Sampler** maximizing $\|a_i - a_j\| / \sqrt{\|z_i - z_j\|^2 + \tau_z^2}$ with minimum action-contrast guard, temporal decay, and adaptive median-distance bandwidth. |
| **M6 `MonotoneUnwarp` dropped `Cube-Gain` from 68.76% → 47.01%; `GainReach` B1 p95 tail latency hit 7.18 ms** | `src/hmi_jepa/models/geometry.py:18`: `torch.logit(bounded, eps=torch.finfo(float32).eps)` (`1.19e-7`) explodes saturated coordinates near `0/1` to `±15.9`, destabilizing ridge probes & variance heads on multiplicative `Cube-Gain`. | **V5-5**: **Smooth Bounded Residual-Logit Unwarp** (`SmoothMonotoneUnwarp`) with safe margin $\delta$ and learnable per-dimension curvature blend $\beta_j$ + lightweight Causal-JEPA spatial token masking aux + latency hygiene (`p95 < 2.0 ms`). |

---

## 3. Detailed Technical Design for V5 Upgrades

### V5-1: Cross-Channel Heteroscedastic Mixture Transport (`hmi_moe_v5` / upgrade `MixtureTransport`)
- **Formulation**: For each mode $m \in \{1,\dots,M\}$ ($M=4$), anchored at `DenoisedHMI0` output $b_t = k^{\text{denoised}} \odot r_t$:
  $$\Delta_m(c, r_t) = \operatorname{diag}(d_m(c))\, r_t + \mathbf{A}_m(c)\, r_t + \delta^{\text{nl}}_m(c), \qquad \log \sigma_m(c) \in [\log \sigma_{\min}, \log \sigma_{\max}]$$
  - For $d \le 6$, $\mathbf{A}_m(c) \in \mathbb{R}^{d \times d}$ has an exact zero diagonal (strictly orthogonal to $d_m(c)$). For $d > 6$, use rank-$r$ factorization $\mathbf{U}_m(c)\mathbf{V}_m^\top$.
  - **Zero-initialization invariant**: Initialize $d_m, \mathbf{A}_m, \delta^{\text{nl}}_m$ to exact zeros so step 0 reproduces `DenoisedHMI0` bit-for-bit (`~7.9 mm` 3D ghost-collision RMSE).
  - **Heteroscedastic Mixture NLL + Routing Regularization**: Use learned per-mode $\sigma_m(c)$ in the symmetric Gaussian mixture NLL + mild router load-balancing/entropy regularization so experts specialize cleanly (e.g., `No->No`, `Hit->No`, `No->Hit` cross-channel impulse, `Gain Flip`).
  - **Decoupled Validation Shrinkage**: Fit constrained least-squares shrinkage $\alpha \in [0, 1]^3$ separately for `(diag, cross_channel, nonlinear)` (or per-dim + branch-regularized) on the inner validation fold so cross-channel `No->Hit` transfer survives even when nonlinear residuals shrink on noisy contact regimes.

### V5-2: Action-Conditioned Precision-Weighted Subspace Belief (`subspace_belief_v5`)
- **Inspiration**: Unifies **M4 Label-Free 16D Subspace**, **T2-Z (Oct 2026)**, **sft-JEPA (2026)**, and **CLWM (Sep 2026)**.
- **Architecture**:
  1. Reuse M4's 16D unsupervised controllable subspace $u_t = W_{\text{ctrl}} z_t$ and FiLM-conditioned factual actor $G_{\eta_0}(u_t, m_{\text{goal}}; z_t)$.
  2. Replace raw-residual EMA with a **Neural Precision-Weighted Disturbance Observer** operating in the 16D subspace:
     - Input at step $k$: $(u_k, a_k, r_k^{(u)}, \sigma_k^{(u)}, m_{\text{obs}, k}^{(u)})$ (all purely visual, zero state labels!).
     - Output: action-invariant disturbance estimate $\hat{e}_k \in \mathbb{R}^{16}$ and positive per-dimension precision $p_k = \operatorname{softplus}(g_{\text{prec}}(\cdot)) + \epsilon_p \in \mathbb{R}_+^{16}$.
     - **Closed-form Bayesian Fusion** across episode steps (explicit caller-owned state `(prec_sum, weighted_e_sum)`, cleanly reset on episode boundaries):
       $$\Lambda_t = \rho \Lambda_{t-1} + p_t, \qquad \bar{e}_t = \frac{\rho \Lambda_{t-1} \bar{e}_{t-1} + p_t \hat{e}_t}{\Lambda_t + 10^{-6}}$$
       (optional gentle forgetting factor $\rho \in (0.85, 1.0]$ handles slowly drifting spatial eddies in `DriftBoat` while $\rho=1.0$ is exact Bayes for fixed gain/offset disturbances!).
     - Residual action correction head $\Delta G_\eta(u_t, m_{\text{goal}}, \bar{e}_t, \log(\Lambda_t + 1), \bar{e}_t \odot m_{\text{goal}})$ (zero-initialized around the factual subspace actor!).
  3. **Training Objective (Multi-Step + CLWM/T2-Z Invariance)**:
     - On coupled forks $(a, a')$ with identical hidden disturbance $\varepsilon$:
       - **Invariance consistency loss**: $\|\hat{e}(a) - \hat{e}(a')\|^2$ (forces $\hat{e}$ to de-condition from $a$ so opposite-sign gain actions reinforce rather than cancel!).
       - **1-step + 2-step belief action loss**: Compute counterfactual control NLL using both single-observation belief $\bar{e}_1 = \hat{e}(a)$ AND fused 2-observation belief $\bar{e}_2$ (combining two transitions from the same persistent episode or noisy-dropout fork pairs, plus simulated uninformative zero-signal steps so $p_k$ learns to down-weight `No->No`!).
     - Target: Maintain **B1 < 1.0 ms**, 100% label-free (`mode="feat"`), and strictly outperform both V4 `M4 Subspace` (83.75%) and V4 `M5 Belief` (68.13%) across multi-step rollouts!

### V5-3: Multi-Round Uncertainty-Weighted D-Optimal Active Fork Acquisition (`d_optimal_active`)
- **Inspiration**: **BADGE**, **BatchBALD**, and **D-Optimal Experimental Design** for regression under covariate shift.
- **Strictly Label-Blind Embedding**: Construct normalized factual-only design vectors $\phi_i \in \mathbb{R}^{d_\phi}$ from $(z_i, a_i, a'_i, a'_i - a_i, \operatorname{clip}(r_i / (\sigma_{a,i} + \epsilon), -3, 3), \hat{\sigma}_{a,i}, \hat{\sigma}_{a',i})$ (zero access to $y_{a'}$ or contact labels!).
- **Sequential Multi-Round Acquisition**:
  - Instead of frozen one-shot Top-K from 8 samples, acquire sequentially in stages aligned with budgets (`warm_start=8 -> 16 -> 32 -> 64 -> 128`), refitting the lightweight 3-head ensemble on the acquired subset after each stage.
  - **Outlier-Clipped Uncertainty Weight**: Compute raw score $u_i = \operatorname{epistemic}_i + \alpha \hat{L}_{\text{var}, i}$, then **winsorize / clip** at the 85th–90th percentile and map to a smooth positive weight $w_i = \operatorname{clamp}(u_i / (\operatorname{median}(u) + \epsilon), 0.5, 2.5)^{0.5}$ so aleatoric noise outliers cannot hijack the batch.
  - **Greedy D-Optimal Leverage Selection (Sherman-Morrison)**: Maintain $\mathbf{M}^{-1} = (\lambda_0 \mathbf{I} + \sum_{j \in S} \phi_j \phi_j^\top)^{-1}$; at each pick choose:
    $$i^\star = \arg\max_{i \notin S} \; w_i \cdot \log\big(1 + \phi_i^\top \mathbf{M}^{-1} \phi_i\big)$$
    and perform the $O(d_\phi^2)$ rank-1 Sherman-Morrison update to $\mathbf{M}^{-1}$.
  - Target: Eliminate covariate-shift crashes (like V4's `-59.98%` on `Cube-Contact`) and match or beat `Random Exact` consistently across budgets `16, 32, 64, 128`.

### V5-4: Action-Contrastive Propensity-Weighted Zero-Reset Pseudo-Forks (`contrastive_pseudo_fork`)
- **Upgrade over V4 `PseudoForkSampler`**:
  - Within each persistent-disturbance episode (`0 < |t_i - t_j| <= window`), filter for nontrivial action contrast $\|a_i - a_j\|_2 \ge \delta_a$ (preventing redundant $a_i \approx a_j$ pairs that waste budget and break Prop. 2 excitation!).
  - Score candidate pairs by:
    $$q(i, j) = \frac{\|a_i - a_j\|_2}{\sqrt{\|z_i - z_j\|_2^2 / d_z + \tau_z^2}} \cdot \exp\!\Big(-\frac{|t_i - t_j| - 1}{\tau_t}\Big)$$
  - Apply **per-episode cap / diversity thinning** so a single lucky episode doesn't dominate `P=128`, and compute **adaptive bandwidth** from the median latent distance of selected pairs (`bandwidth = clamp(median_dist, min_bw, max_bw)`) so similarity weights stay well-conditioned across all budgets `16 -> 128`!

### V5-5: Smooth Invertible Residual-Logit Unwarp (`smooth_monotone_unwarp`) + Causal-JEPA Spatial Masking + Tail-Latency Hygiene
- **Smooth Unwarping**:
  $$\phi_\beta(u) = (1 - g) \cdot (2u - 1) + g \cdot \frac{\operatorname{logit}(\operatorname{clip}(u, \delta, 1 - \delta))}{\operatorname{logit}(1 - \delta)}, \qquad g = \sigma(\beta) \in (0, 1), \; \delta = 10^{-2}$$
  - Strictly monotone increasing everywhere on $(0, 1)$, bounded within $[-1, 1]$ (cannot explode to $\pm 15.9$!), analytically invertible via Newton/bisection or closed-form spline, and learnable per-dimension curvature gate $\beta_j$ (plus outer positive scale/bias).
  - Verify it **strictly matches or beats BOTH `Bounded` and V4 raw `MonotoneUnwarp`** across all 5 regimes including `Cube-Gain`!
- **Lightweight Causal-JEPA Spatial Masking Auxiliary Loss** (optional flag on `VisualJEPAWorldModel`, inspired by Nam et al., ICML 2026):
  - During world-model training, randomly mask 25% of spatial tokens at `t` and predict next-step unmasked spatial token innovations from the remaining context tokens + action, encouraging interaction-aware features on contact scenes (`ContactPush`, `Cube-Contact`).
- **Latency Tail Hygiene**:
  - In `measure_latency_ms` / `CounterfactualPolicy.benchmark`: increase GPU warmup (e.g., 20 warmup steps + `gc.collect()` / disable GC during timing window) and fuse small redundant tensor copies so B1 mean stays `< 1.0 ms` and B1 **p95 < 2.0 ms** across all 5 regimes (eliminating V4's 7.18 ms `GainReach` p95 jitter).

### V5-6: Multi-Seed Rigor & Presentation Pack Upgrade
- Run **3 seeds (`[0, 1, 2]`)** on the RTX 4090 for the full V5 benchmark (`configs/benchmark_v5.yaml`) — optimizing data collection/caching if needed so 3 seeds finish cleanly in ~6–10 minutes total.
- Export mean ± std (and 95% paired CI / win counts across seeds) to `runs/v5_benchmark/summary.md`, `runs/v5_benchmark/tables.tex`, and publication-grade figures (`comparison.png/pdf`, `cube_rollout.png/pdf`, `dynamic_distractors.png/pdf`, `fork_scaling.png/pdf`, `belief_horizon.png/pdf` showing error vs rollout step `t=1..4`!) plus `runs/v5_benchmark/presentation_v5.zip`.
- Keep all 52 existing tests passing AND add targeted unit/property tests for every V5 upgrade (V5-1 through V5-5), including:
  - Cross-channel `No->Hit` impulse recovery test on synthetic bilinear contact residuals;
  - Opposite-sign gain-fault test proving `AmortizedT2ZSubspaceController` improves accuracy over multi-step sign flips where raw EMA cancels out;
  - D-optimal active sampler test proving diversity + covariate-shift robustness + strict label-blindness (zero access to unpurchased outcomes);
  - Action-contrastive pseudo-fork test proving high action contrast + monotonic scaling;
  - `SmoothMonotoneUnwarp` strict monotonicity, boundedness at $u \in \{10^{-6}, 1-10^{-6}\}$, and round-trip invertibility;
  - Synchronized B1/B64 latency tail-stability check & `torch.export` compatibility for all V5 policies.
