"""Replay the first eligible held-out plans and recover full-precision fork commands."""

from pathlib import Path

import numpy as np
import torch

from .. import ENV_REGISTRY
from ..models import CounterfactualPolicy, VisualJEPAWorldModel
from .benchmark_training import build_actor
from .rollouts import load_demo_inputs, rollout


def original_commands(env, cases, seed):
    """Reconstruct float64 commands from the test stream before tensor conversion.

    With distractors off, rendering and stepping consume no randomness. Verify
    each selected disturbance and both float32 logged actions before replay.
    """
    if env.distractor:
        raise ValueError("This replay requires deterministic renders")
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[3])
    selected = {c["index"]: c for c in cases}
    commands = {}
    for i in range(max(selected) + 1):
        state = env.reset(rng)
        eps = env.sample_disturbance(rng, state)
        a, b = env.sample_action(rng, state), env.sample_action(rng, state)
        if i in selected:
            case = selected[i]
            for value, key in [(eps, "eps"), (a.astype(np.float32), "a"), (b.astype(np.float32), "b")]:
                np.testing.assert_array_equal(value, case[key].numpy())
            commands[i] = a, b
    return commands


def replay_first(root, name, render=False):
    saved = torch.load(Path(root) / f"{name}_demo.pt", map_location="cpu", weights_only=True)
    cfg = saved["cfg"]
    spec = cfg["regimes"][name]
    if cfg["seed"] != 0 or saved["backend"] != "mujoco":
        raise ValueError("Expected seed-zero MuJoCo snapshot")
    env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
    plan = load_demo_inputs(saved, 0, torch.device("cpu"))
    if spec["target"] == [0, 3]:
        marker = plan["target"][0].copy()
        marker[3:] = marker[:3]
        marker[5] += 0.017  # compensate for the renderer's cube-base offset
        plan["display_goal"] = marker
    enc, reg = cfg["encoder"], cfg["regularizer"]
    films = {}
    try:
        for key, weights in saved["weights"].items():
            wm = VisualJEPAWorldModel(
                enc["name"],
                enc["kwargs"],
                reg["name"],
                reg["kwargs"],
                env.action_dim,
                env.readout_dim,
                hidden_dim=128,
                residual_readout=True,
            )
            mode = cfg["controllers"][key]["mode"]
            policy = CounterfactualPolicy(wm, controller=build_actor(cfg, wm, key, mode), readout_mode=mode)
            policy.load_state_dict(weights)
            films[key] = rollout(env, policy.eval(), plan, spec, cfg["eval"]["horizon"], render=render)
    finally:
        env.close()
    return saved["indices"][0], spec, films
