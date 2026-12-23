# Unified V7 benchmark

Use an editable installation with the MuJoCo and dev extras, OGBench 1.2.2 and MuJoCo 3.3.7. On the PPU host, the vendor PyTorch 2.9.0 build and SDK are required. Set MUJOCO_GL before Python imports MuJoCo. The four-device launcher defaults to OSMesa.

    bash scripts/run_v7_ppu.sh

To run the same configuration manually, use the following commands from the repository root.

    python -m hmi_jepa.pipelines.benchmark_v7 --prepare
    CUDA_VISIBLE_DEVICES=0 python -m hmi_jepa.pipelines.benchmark_v7 --job scene_drawer 0
    # Repeat --job for the other 17 task/seed combinations.
    python -m hmi_jepa.pipelines.benchmark_v7 --publish

The default output directory is runs/v7_unified. Publication reads completed per-job ledgers, checks the complete matrix and writes metrics.jsonl, summary.md, tables.tex and config.yaml. Use a fresh output directory after any training or evaluation change. The cache fingerprint covers the environment source, data collector, regime specification, seed and cohort sizes. Each cache includes physical snapshots for evaluation, with the two scene lock bits appended to the MuJoCo integration vector. Only the policy RGB, logged command and goal image enter closed-loop inference. Parallel simulator workers each own their native model, integration data and renderer.

## Protocol

- Seeds 0, 1 and 2 share the same per-task cohorts across methods. The 384 paired forks split into 326 training and 58 inner validation pairs. The mixture selects its checkpoint and shrinkage on these 58 pairs. Test outcomes never enter fitting or selection.
- The V6 compact backbone has 48 coordinates. LeWM and CWM share SIGReg weights. Fork-JEPA uses the repository lookback regularizer. A2-JEPA and HMI share the SIGReg and IDM encoder. A-JEPA and its smooth unwarp diagnostic train separate models with the same contrastive weight. These method names describe repository implementations.
- CF scores compare physical displacements after subtracting the predicted initial readout and undoing factual scales. Only the designated target coordinates enter R² and ghost RMSE. Ledger distances are native units, including metres for the two continuous 3D targets. A missing ghost RMSE with count zero is undefined.
- Control goals are the first 64 alternatives outside the target tolerance. Button selection requires a changed bit and success additionally requires EE error at most 20 mm. A button hit means a net toggle during that macro-step. Drawer hits include any gripper-to-handle contact. Wall-Bounce includes reflections at the outer boundary. Its 0.12 tolerance is one quarter of the 0.48 step scale.
- CEM minimizes squared error in the full, factually normalized image readout. All four planners share the candidate RNG seed. Direct inverse actors and CEM are built from repository components. The factual INTACT inverse actor is shared with its rigid correction. V6 uses visual features and an exact step-zero subspace anchor. Detached state probes are used for readout baselines and CF scoring.
- Primary latency is wall-independent synchronized CUDA-event time for eager RGB inference at B1 and B64. The V6 recurrent measurement uses populated history. Deterministic direct policies also record validated graph replay latency. Stochastic CEM samples fresh populations, so it has no graph parity measurement.
