# HMI-JEPA & CF-LeapBench (V3.0 Baseline -> V4 Optimization)

Modular PyTorch implementation of **Hindsight Mental-Model Imagination JEPA (HMI-JEPA)** and **CF-LeapBench (2D + 3D OGBench Cube)** based on `../main.pdf`.

## Project Layout

- `configs/`: Declarative YAML experiment configurations (orthogonal env / encoder / regularizer / transport / controller).
- `src/hmi_jepa/registry.py`: Orthogonal plugin registries to avoid versioned script sprawl.
- `src/hmi_jepa/envs/`: Unified `CounterfactualEnv` protocol with exact zero-error state restoration (`DriftBoat`, `GainReach`, `ContactPush`, `WallBounce`, `OGBenchCube3D`).
- `src/hmi_jepa/models/`: Visual encoders (`VanillaCNN`, `CoordConvCNN`, `PatchViTTiny`, `PixelAE`), anti-collapse regularizers (`SIGReg`, `SADL`, `A-JEPA`, `Lookback`, `IDM`), world model, residual transport (`RigidCWM`, `HMI-0`, `HMI-Sparse`), and controllers (`CEM`, `INTACT-Direct`, `HMI+INTACT-Direct`, `HMI+Guarded-A`).
- `src/hmi_jepa/eval/`: Causal/counterfactual metrics (MCC, M-ID-Δ, CF-R², ρ, 4-quadrant contact breakdown, AUROC, synchronized latency), exact physics MC diagnostics, and Single-Source-of-Truth `ResultStore`.
- `src/hmi_jepa/pipelines/`: Unified training, evaluation, and figure generation pipelines.
- `tests/`: Physics restoration, mathematical invariants (Thm 1/2, anti-leakage), and end-to-end smoke tests.

## Quickstart

```bash
# Run tests
.venv/bin/pytest -v

# Verify exact 2D physics diagnostics (Appendix B)
.venv/bin/python -m hmi_jepa.eval.physics_diagnostics

# Run unified smoke training + evaluation pipeline
.venv/bin/python -m hmi_jepa.pipelines.train_pipeline --config configs/default.yaml --fast-smoke
```
