"""Exact zero-error state restoration and Appendix B analytical physics diagnostics tests."""

from __future__ import annotations

import numpy as np
import pytest

from hmi_jepa.envs import (
    ContactPushEnv,
    DriftBoatEnv,
    GainReachEnv,
    OGBenchCube3DEnv,
    WallBounceEnv,
)
from hmi_jepa.eval.physics_diagnostics import diagnose_env_mc


@pytest.mark.parametrize(
    "env_factory",
    [
        lambda: DriftBoatEnv(eddy_length=2.5),
        lambda: DriftBoatEnv(eddy_length=1000.0, distractor=True),
        lambda: GainReachEnv(gain_lambda=0.0),
        lambda: GainReachEnv(gain_lambda=1.0),
        lambda: ContactPushEnv(disturbance_mode="actuator_offset"),
        lambda: ContactPushEnv(disturbance_mode="block_friction"),
        lambda: WallBounceEnv(eta_policy=0.15),
        lambda: OGBenchCube3DEnv(regime="cube_contact", prefer_mujoco=False),
        lambda: OGBenchCube3DEnv(regime="cube_gain", prefer_mujoco=False),
    ],
)
def test_exact_zero_error_restoration_and_render_shapes(env_factory) -> None:
    env = env_factory()
    max_err = env.verify_exact_restoration(n_trials=16, seed=42)
    assert max_err == 0.0

    rng = np.random.default_rng(7)
    fk = env.sample_coupled_fork(rng)
    assert fk.parent_obs.shape == (64, 64, 3)
    assert fk.outcome_a.obs.shape == (64, 64, 3)
    assert fk.outcome_b.obs.shape == (64, 64, 3)
    assert np.all((fk.parent_obs >= 0.0) & (fk.parent_obs <= 1.0))

    hd = env.render(size=256, goal_state=fk.outcome_b.next_state)
    assert hd.shape == (256, 256, 3)


def test_gain_reach_reproduces_analytical_rho_rr_formula() -> None:
    for lam in (0.0, 0.5, 1.0):
        env = GainReachEnv(gain_lambda=lam, readout_type="joints")
        diag = diagnose_env_mc(env, n_parents=120, n_alts=3, n_mc=24, seed=123)
        theory = GainReachEnv.theoretical_rho_rr(lam)
        assert abs(diag["rho_rr"] - theory) < 0.18, f"lambda={lam}: got {diag['rho_rr']:.3f}, theory={theory:.3f}"


def test_drift_boat_smooth_limit_is_additive() -> None:
    env_smooth = DriftBoatEnv(eddy_length=1000.0)
    diag_smooth = diagnose_env_mc(env_smooth, n_parents=80, n_alts=2, n_mc=24, seed=5)
    assert diag_smooth["rho_rr"] < 0.05
    assert diag_smooth["ideal_rr_r2"] > 95.0
