# HMI-JEPA V6 Packaged Upgrade Specification (Presentation-Ready Flagship Release)

This release packages three high-impact upgrades on top of V5 (`commit efa8e04`) to eliminate the V4/V5 controller split, validate plug-and-play generalization on Meta's **Frozen DINOv3** vision foundation model (directly challenging CWM [Nov 2026] on its home turf), and produce unmistakable Computer Vision visual proof for the Project Presentation.

## Local Assets & Environment Ready
- **Python venv**: `.venv/bin/python`, `.venv/bin/pytest` (PyTorch `2.14.1+cu130`, `timm==1.0.32`, `transformers==5.20.2`, `safetensors==0.8.0`, `torchvision==0.29.2`, MuJoCo + OGBench) on **NVIDIA GeForce RTX 4090**.
- **Pre-downloaded Official DINOv3 Weights**: `/home/ubuntu/.cache/dinov3-vits16-pretrain-lvd1689m` (`facebook/dinov3-vits16-pretrain-lvd1689m`, ViT-S/16 with Gram-anchored dense patch tokens).
- **Provenance**: Keep `runs/v4_benchmark/` and `runs/v5_benchmark/` strictly intact. Write all V6 outputs to `runs/v6_benchmark/`.

---

## Deliverable 1 (`V6-1`): Unified Precision-Anchored Subspace Controller (`unified_hmi_v6`)

### Problem Solved
In V5 (3 seeds), `V4 Subspace` won contact/eddy tasks (`DriftBoat 78.13%`, `ContactPush 94.79%`, `Cube-Contact 79.17%`), while `V5 Precision Belief` won multiplicative-gain tasks (`GainReach 85.42%`, `Cube-Gain 87.50%`) and steps `t=2..4` error (`1.28` vs `1.55`). That split happened because `V5 Precision` replaced M4's strong single-step counterfactual anchor at `t=1` (causing `First SR` drops on `ContactPush` and `Cube-Contact`) and lacked a spatial-shift forgetting gate for `DriftBoat`.

### Architecture Design (`src/hmi_jepa/models/unified_v6.py`, registered in `CONTROLLER_REGISTRY` as `unified_hmi_v6`)
1. **Exact Single-Step Anchor (`t = 0`)**:
   - Reuse the trained label-free 16D controllable subspace actor + single-step residual correction head (`M4 Subspace`) as the exact `t = 0` anchor:
     $$a_{\text{anchor}} = a_{\text{M4}}(u_t, m_{\text{goal}}, a_{\text{prev}}, u_{\text{obs}}, r_{\text{prev}}, \sigma_{\text{prev}})$$
2. **Action-Conditioned Precision-Weighted Belief with Learned Spatial Forgetting**:
   - Keep the V5 action-conditioned disturbance observer $\psi_{\text{dob}}(u_k, a_k, r_k^{(u)}, \sigma_k^{(u)}, m_{\text{obs},k}^{(u)}) \mapsto (\hat{e}_k, p_k > 0)$ trained with CLWM/T2-Z same-disturbance invariance loss ($\|\hat{e}(a) - \hat{e}(a')\|^2$).
   - Add a **learned state-shift forgetting factor** $\rho_k = \sigma(w_\rho^\top [u_k, u_k - u_{k-1}, \|u_k - u_{k-1}\|_2]) \in (0, 1)$ when fusing across steps $k \ge 1$ so spatially varying currents (`DriftBoat`) gracefully decay stale residuals while stationary disturbances (`GainReach`, `Cube-Gain`, `Cube-Contact`) retain $\rho_k \approx 1$:
     $$\Lambda_t = \rho_t \Lambda_{t-1} + p_t, \qquad \bar{e}_t = \frac{\rho_t \Lambda_{t-1} \bar{e}_{t-1} + p_t \hat{e}_t}{\Lambda_t + \epsilon}$$
3. **Zero-Initialized Confidence-Gated Multi-Step Refinement**:
   - Compute a zero-initialized multi-step belief refinement $\Delta a_{\text{belief}}(\bar{e}_t, \log(\Lambda_t + 1), u_t, m_{\text{goal}}, \bar{e}_t \odot m_{\text{goal}})$ multiplied by a **multi-step evidence gate** $\gamma_t \in [0, 1]$ that equals **exact `0.0` at `t = 0`** (single observed step, before a second interaction confirms persistent disturbance) and smoothly activates for `t >= 1` proportional to accumulated precision confidence!
   - Final action: $a_t = \operatorname{clip}(a_{\text{anchor}} + \gamma_t \Delta a_{\text{belief}}, -a_{\max}, a_{\max})$.
   - **Guaranteed invariant**: At step `t = 0`, `unified_hmi_v6` reproduces `M4 Subspace` **bit-for-bit** (preserving `94.8% ContactPush` and `79.2% Cube-Contact`), while for `t >= 1` it locks onto persistent gain faults and suppresses multi-step drift!
4. **Performance & Latency Targets (3 Seeds `[0, 1, 2]` across all 5 regimes)**:
   - Beat BOTH `V4 Subspace (81.98%)` and `V5 Precision (82.19%)` on 5-regime **Macro SR** (target **~84–88%**), strictly preserve/match `M4` on contact & `DriftBoat` while matching/beating `V5 Precision` on `GainReach` & `Cube-Gain` and steps `t=2..4` error.
   - Maintain **sub-millisecond B1 latency** (`mean < 1.0 ms`, `p95 < 1.5 ms`) via CUDA Graph & pass `torch.export`.

---

## Deliverable 2 (`V6-2`): Frozen DINOv3 (`ViT-S/16`) Drop-In Counterfactual Plug-In (3D MuJoCo `Cube-Contact` & `Cube-Gain`)

### Scientific Purpose
Directly test whether our zero-fork denoised spatial gating, cross-channel mixture transport, zero-reset pseudo-forks, and label-free subspace control work **drop-in on top of Meta's frozen DINOv3 vision foundation model** (matching CWM [Nov 2026]'s frozen-foundation setup!) without fine-tuning a single backbone weight.

### Architecture Design (`src/hmi_jepa/models/dinov3_adapter.py`, registered in `ENCODER_REGISTRY` as `dinov3_vits16_frozen`)
1. Load `/home/ubuntu/.cache/dinov3-vits16-pretrain-lvd1689m` via `transformers.AutoModel` (frozen, `eval()`, ImageNet normalization, fp16/bf16 autocast on GPU, deterministic resizing of rendered RGB to `128×128` or `224×224` — choose resolution e.g. `128×128` yielding an `8×8 = 64` Gram-anchored dense patch grid, or `160×160` yielding `10×10 = 100` patches; explicitly strip `[CLS]` and register tokens using `cfg.num_register_tokens` so spatial tokens form an exact `H_p × W_p` grid!).
2. **Fast Frozen Feature Caching**: Extract & cache DINOv3 pooled + spatial patch tokens once per split/seed so training lightweight adapter/projection (optional linear/PCA-whitened bottleneck into compact latent + full patch grid for `SpatialResidualGate`) and evaluating all counterfactual heads runs fast on RTX 4090!
3. **3-Seed Real MuJoCo 3D Comparison (`Cube-Contact` & `Cube-Gain`, seeds `[0, 1, 2]`)**:
   Benchmark the exact plug-in ladder on **Frozen DINOv3** (using 128×128 or 224×224 real MuJoCo RGB renders!):
   - `DINOv3 + Rigid CWM (K=I)` (CWM baseline on frozen DINOv3!)
   - `DINOv3 + V3 HMI-0`
   - `DINOv3 + V3 HMI-Sparse`
   - `DINOv3 + M1 Denoised + Spatial Patch Gate` (**0-Fork, 0-Reset** on DINOv3 Gram-anchored dense tokens!)
   - `DINOv3 + V5 Cross-Channel Mixture` (Exact forks `P=384`)
   - `DINOv3 + Zero-Reset Pseudo-Forks` (**0-Reset** natural episode pairs at `P=32 / 64`!)
   - `DINOv3 + Unified Subspace Control` (Label-free closed-loop 3D manipulation on frozen DINOv3, compared vs `DINOv3 + INTACT-Direct` and `DINOv3 + CWM + INTACT`!)
   - Measure **both** (a) full RGB + DINOv3 forward latency and (b) incremental counterfactual plug-in head latency (showing the plug-in adds `< 0.5 ms` on top of any foundation model!).

---

## Deliverable 3 (`V6-3`): CV Showstopper Visuals + GitHub Showcase Sync (`docs/`)

Generate clean, publication-grade PNG & PDF figures in `runs/v6_benchmark/figures/` directly from `runs/v6_benchmark/metrics.jsonl` and live 256×256 MuJoCo rollouts (zero hardcoded numbers!):

1. **`dinov3_causal_heatmaps.png / .pdf` (THE CV SHOWSTOPPER)**:
   - Unsupervised emergent causal spatial gating overlaid on 256×256 MuJoCo UR5e + purple cube frames using **Frozen DINOv3 dense patch tokens** (zero object bounding boxes!).
   - Show 2 contrasting real MuJoCo test cases side by side:
     - **Row 1 (`Hit → No`, Ghost-Collision Suppression)**: Factual frame pair (gripper hits cube) → Observed DINOv3 patch innovation map (bright on both gripper & cube) → Zero-fork predicted retention map for alternative non-contact action (gripper stays active, untouched purple cube turns dark/attenuated!) → Quantitative error callout (`DINOv3 + Rigid CWM` vs `DINOv3 + Denoised Spatial Gate`).
     - **Row 2 (`Hit → Hit` or `No → Hit`, Real Contact Preservation)**: Shows the spatial gate preserving high retention over the cube region when the alternative action actually interacts with the cube!
2. **`dinov3_foundation_benchmark.png / .pdf`**:
   - Clean 3-seed comparison of **Compact End-to-End (64×64)** vs **Frozen DINOv3-ViT-S/16** across `Cube-Contact` and `Cube-Gain`: CF-R², 3D `Hit → No` ghost-collision RMSE, 0-Reset Pseudo-Forks, and closed-loop SR!
3. **`unified_v6_control.png / .pdf`**:
   - Shows the **single unified model (`V6 Unified`)** across all 5 regimes (per-regime SR bars with 3-seed SD, Macro SR vs B1 latency Pareto, and 4-step error horizon curves `t=1..4` comparing `V3 HMI Rd.`, `V4 Subspace`, `V5 Precision`, and `V6 Unified`) — proving the V4/V5 split is resolved!
4. **`cube_dual_rollout.png / .pdf`**:
   - Side-by-side 256×256 MuJoCo 4-step replay strips for **BOTH `Cube-Contact` AND `Cube-Gain`** comparing `CWM + INTACT` vs `V6 Unified` on the first eligible seed-0 cases (unbiased selection!).
5. **Presentation Archive & GitHub `docs/` Showcase**:
   - Bundle `runs/v6_benchmark/presentation_v6.zip` (all PNG/PDF figures, `summary.md`, `tables.tex`, `metrics.jsonl`).
   - Copy the polished V6 PNG figures + concise `docs/RESULTS.md` into `docs/` (tracked by Git!) and update `README.md` with visual figure previews + key 3-seed V6 results so the private GitHub repo renders cleanly as a flagship CV project.

---

## Verification & Quality Gates
1. Keep all 80 existing tests passing and add unit/property/anti-leakage tests (`tests/test_v6_unified_and_dinov3.py`) verifying:
   - `unified_hmi_v6` step-0 exact equivalence to `M4 Subspace`, multi-step gain-fault refinement, spatial forgetting gate bounds `(0, 1)`, explicit episode reset isolation, `torch.export`, and CUDA Graph latency (`B1 mean < 1.0 ms`, `p95 < 1.5 ms`).
   - `dinov3_vits16_frozen` exact register-token stripping, spatial patch grid alignment (`H_p × W_p`), frozen-parameter guard (`requires_grad == False`), and spatial gate heatmap shape/range checks.
2. Run `.venv/bin/pytest -v` until 100% green with zero warnings.
3. Run the 3-seed V6 benchmark + DINOv3 3D benchmark + figure generation on RTX 4090, visually inspect all generated figures, commit cleanly in git (including `docs/` and updated `README.md`), and report all numbers strictly from `runs/v6_benchmark/metrics.jsonl`.
