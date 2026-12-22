# HMI-JEPA Method & Code Architecture Optimization Brief

Reference paper: `../main.pdf` (*Where Does Counterfactual JEPA Break? Hindsight Mental-Model Imagination for Contact-Rich and Search-Free Control*, Version 3.0).

## Baseline Context & Known Bottlenecks from `main.pdf`

1. **3D Zero-Fork `HMI-0` Gate Over-Conservatism ($k \approx 0.85$)**:
   - In 3D MuJoCo `Cube-Contact`, `HMI-0` barely reduces `Hit->No` ghost collision RMSE (`26.2 mm` vs `LeWM+CWM 27.1 mm`, `Oracle 5.5 mm`).
   - Root cause: Eq. (3) uses raw heteroscedastic $\hat{\sigma}_j(z, a)$ which includes 3D RGB aleatoric observation noise floor $\sigma_{\text{obs}}$, preventing $k_j^{\text{0-fork}} \to 0$ on non-contact branches.
2. **3D Contact Post-Bifurcation Over-Smoothing (`∆Cube R² = +10.0%` vs `Oracle 41.2%`)**:
   - Deterministic MMSE transport head $\mathcal{T}_\psi$ (Eq. 4–5) averages multi-modal post-contact bifurcations under L2 loss.
3. **Dependence on Exact-Reset Coupled Forks ($P \le 1024$)**:
   - Real-world / non-resettable robots cannot reset to identical $(s_t, \varepsilon_t)$. Need a zero-reset relaxation exploiting locally persistent disturbances within episodes.
4. **Feature (`Feat.`) vs Readout (`Rd.`) Split & `INTACT` Control Gap**:
   - `Feat.` wins contact prediction (`42.3%` vs `28.1%` 2D Push; `+10.0%` vs `+3.5%` 3D Contact), while `INTACT` control strongly depends on low-dim `Rd.` (`68.5%` vs `54.6%` 2D Macro; `59.3%` vs `42.3%` 3D Contact).
5. **Active Fork Acquisition Null Finding (Fig. 4c)**:
   - Selecting forks purely by $\hat{L}_{\text{var}}$ matches random sampling for $P \ge 64$ because $\hat{L}_{\text{var}}$ is blind to equal-variance sign flips (`Gain Flip`) and cross-channel rotations (`No->Hit`) per Theorem 2 Part 2.
6. **DriftBoat Planning Degradation (`33.2%` V2-A -> `8.8%` V2-B) & Single-Step Limitation**:
   - Single-step residual $r_0$ lacks online recurrent disturbance belief accumulation across spatial eddies / multi-step rollouts.
7. **Unclosed Anti-Collapse Geometry Synergy (Fig. 2b)**:
   - `A-JEPA + T_ψ` reverses to SOTA on DriftBoat (`94.4%`) and GainReach (`86.3%`), while `CoordConv + IDM` fixes visual predictability bias on ContactPush (`15.4% -> 81.3%` pusher R²). They were never unified into a single architecture.
8. **Engineering / Reproducibility Gaps in V3.0**:
   - Script sprawl (`run_v2a`, `run_v2b`, `run_v2c`, `run_v3`), inconsistent metric/latency reporting across paper sections (`1.90` vs `2.19` vs `2.48 ms`; `-3115%` vs `-18783%`), lack of Single-Source-of-Truth metric store and automated verification of Theorem 1/2 & anti-leakage invariants.

---

## Target Optimization Agenda (Prioritized)

### Method Optimizations
- **M1 (Excess-Variance + Spatial Token Gating for 3D `HMI-0`)**:
  - Estimate per-dimension observation noise floor $\hat{\sigma}_{\text{floor}}^2(z_t)$ and compute denoised excess-variance gate with temperature sharpening $\gamma$, plus optional patch/spatial-map residual gating so actuator vs object regions separate without labels.
- **M2 (Mode-Mixture / MoE Transport `MoE-T_ψ` or Residual Flow Head)**:
  - Upgrade $\mathcal{T}_\psi$ with a lightweight $M$-mode mixture (e.g., $M=4$ experts corresponding to contact/gain modes) trained with soft/WTA or Mixture-Gaussian NLL while preserving `< 2.5 ms` inference speed and zero-init stability around `HMI-0`.
- **M3 (Zero-Reset In-Episode Pseudo-Forks for Persistent Disturbances)**:
  - Implement a `PseudoForkSampler` that pairs nearby states $(z_t, a_t, z_{t+1})$ and $(z_{t'}, a_{t'}, z_{t'+1})$ within the same locally-persistent-disturbance episode using similarity-weighted symmetric transport loss, enabling training without simulator reset.
- **M4 (IDM-Aligned Controllable Intent Subspace for Label-Free `HMI+INTACT`)**:
  - Introduce a low-dimensional unsupervised controllable bottleneck $u_t = W_{\text{ctrl}} z_t \in \mathbb{R}^{16..32}$ shaped by IDM + action contrast, paired with FiLM conditioning on full $z_t$ inside `HMI+INTACT-Direct` to close the `Feat.` vs `Rd.` closed-loop gap without state probes.
- **M5 (Ensemble Epistemic Active Fork Query + Recurrent Disturbance Belief)**:
  - Replace single-head $\hat{L}_{\text{var}}$ acquisition with lightweight `3-Head Ensemble Disagreement + L_var` active selection to catch sign flips & cross-channel jumps (targeting oracle-beating accuracy at $P=16\text{--}32$).
  - Add a recurrent disturbance belief module (EMA / GRU) for multi-step closed-loop adaptation (and diagnose/fix `DriftBoat` planning).
- **M6 (Unified `A-JEPA + CoordConv + IDM + Invertible Un-Warping` Geometry)**:
  - Close the Geometry Reversal loop by combining coordinate-identifiable / anti-collapse geometry with `CoordConv + IDM` and an optional invertible monotone un-warping layer before transport.

### Code & Engineering Design Optimizations
- **C1**: Keep strict orthogonal Registry + YAML config-driven design (`envs`, `encoders`, `regularizers`, `transports`, `controllers`, `samplers`).
- **C2**: Clean `CounterfactualEnv` protocol with exact snapshot restoration checks, 64x64 / 256x256 rendering, and graceful 3D MuJoCo/OGBench vs analytic fallback.
- **C3**: Single Source of Truth `ResultStore` (JSONL/CSV) + automated figure/table exporter + consistency verifier (zero hardcoded paper numbers, unified CUDA/CPU Event synchronized latency benchmarker).
- **C4**: Self-contained low-latency `CounterfactualPolicy` inference wrapper (`torch.compile`-ready) + lightweight reproducible comparison script / CLI demo generator (e.g., side-by-side trajectory comparison GIF/PNG).
- **C5**: Comprehensive `pytest` suite covering:
  - Exact zero-error state restoration across all envs
  - Exact GainReach analytical $\rho_{\text{RR}}(\lambda)$ match
  - Strict zero-leakage fork split guard (`train_fork ∩ val_fork ∩ test_parent == ∅`)
  - Theorem 1 numerical convergence to $\mathbf{K}^\star = \mathbf{C}_{a',a}\mathbf{\Sigma}_a^+$
  - Theorem 2 lower bound invariant $\hat{L}_{\text{var}} \le \rho_{\text{RR}}$
  - End-to-end 2D & 3D smoke tests and benchmark regression tests for every newly added method (M1–M6).
