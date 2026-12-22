"""Exact simulator Monte Carlo diagnostics reproducing Appendix B Table 5 of main.pdf."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..envs.base import CounterfactualEnv
from ..envs.contact_push import ContactPushEnv
from ..envs.drift_boat import DriftBoatEnv
from ..envs.gain_reach import GainReachEnv
from ..envs.wall_bounce import WallBounceEnv
from .metrics import compute_cf_r2, compute_relative_risk_rho


def diagnose_env_mc(
    env: CounterfactualEnv,
    n_parents: int = 256,
    n_alts: int = 3,
    n_mc: int = 32,
    seed: int = 0,
) -> Dict[str, float]:
    """Compute exact Oracle (No Outcome), Copy, Ideal RR (Oracle Means) R^2 and relative risk rho."""
    rng = np.random.default_rng(seed)
    y_true_list: List[np.ndarray] = []
    y_orc_list: List[np.ndarray] = []
    y_copy_list: List[np.ndarray] = []
    y_rr_list: List[np.ndarray] = []

    for _ in range(n_parents):
        s0 = env.reset(rng)
        snap = env.get_snapshot()
        eps = env.sample_disturbance(rng, s0)
        a_fact = env.sample_action(rng, s0)

        out_fact = env.step_with_disturbance(a_fact, eps)
        env.restore_snapshot(snap)
        y_fact = out_fact.readout

        # Use common MC disturbance draws across factual & alternative actions to eliminate MC contrast bias
        eps_mc = [env.sample_disturbance(rng, s0) for _ in range(n_mc)]
        mc_fact = []
        for eps_m in eps_mc:
            mc_fact.append(env.step_with_disturbance(a_fact, eps_m).readout)
            env.restore_snapshot(snap)
        mu_fact = np.mean(mc_fact, axis=0)

        for _ in range(n_alts):
            a_alt = env.sample_action(rng, s0)
            out_alt = env.step_with_disturbance(a_alt, eps)
            env.restore_snapshot(snap)
            y_alt = out_alt.readout

            mc_alt = []
            for eps_m in eps_mc:
                mc_alt.append(env.step_with_disturbance(a_alt, eps_m).readout)
                env.restore_snapshot(snap)
            mu_alt = np.mean(mc_alt, axis=0)

            y_rr = y_fact + (mu_alt - mu_fact)
            y_true_list.append(y_alt)
            y_orc_list.append(mu_alt)
            y_copy_list.append(y_fact)
            y_rr_list.append(y_rr)

    yt = np.stack(y_true_list, axis=0)
    yo = np.stack(y_orc_list, axis=0)
    yc = np.stack(y_copy_list, axis=0)
    yr = np.stack(y_rr_list, axis=0)

    return {
        "n_queries": float(len(yt)),
        "oracle_r2": compute_cf_r2(yo, yt),
        "copy_r2": compute_cf_r2(yc, yt),
        "ideal_rr_r2": compute_cf_r2(yr, yt),
        "rho_rr": compute_relative_risk_rho(yr, yt, yo),
    }


def run_exact_2d_diagnostics(n_parents: int = 256, n_mc: int = 32, seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Run exact physics diagnostics across CF-LeapBench regimes."""
    suites: Dict[str, CounterfactualEnv] = {
        "drift_boat_L1.25": DriftBoatEnv(eddy_length=1.25),
        "drift_boat_L1000": DriftBoatEnv(eddy_length=1000.0),
        "gain_reach_l0.00": GainReachEnv(gain_lambda=0.0),
        "gain_reach_l0.50": GainReachEnv(gain_lambda=0.5),
        "gain_reach_l1.00": GainReachEnv(gain_lambda=1.0),
        "gain_reach_cos_q1": GainReachEnv(gain_lambda=0.0, readout_type="cos_q1"),
        "contact_push_offset": ContactPushEnv(disturbance_mode="actuator_offset"),
        "wall_bounce": WallBounceEnv(eta_policy=1.0),
    }
    results: Dict[str, Dict[str, float]] = {}
    for key, env in suites.items():
        results[key] = diagnose_env_mc(env, n_parents=n_parents, n_mc=n_mc, seed=seed)
    return results


if __name__ == "__main__":
    summary = run_exact_2d_diagnostics(n_parents=128, n_mc=32, seed=0)
    print(f"{'Setting':<22} {'Orc R2':>8} {'Copy R2':>9} {'RR R2':>9} {'rho':>8}")
    for name, m in summary.items():
        print(f"{name:<22} {m['oracle_r2']:8.2f} {m['copy_r2']:9.2f} {m['ideal_rr_r2']:9.2f} {m['rho_rr']:8.4f}")
