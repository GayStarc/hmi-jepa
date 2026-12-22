"""Unified end-to-end 2D/3D HMI-JEPA training & evaluation pipeline (replaces versioned scripts)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml

# Trigger registry registrations on import
from .. import envs as _envs  # noqa: F401
from .. import models as _models  # noqa: F401
from ..eval.metrics import compute_auroc, compute_cf_r2, compute_mcc_spearman
from ..eval.result_store import ResultRecord, ResultStore
from ..models import CounterfactualPolicy, DenoisedHMI0
from ..samplers import assert_disjoint_parents
from ..models.world_model import VisualJEPAWorldModel
from ..registry import CONTROLLER_REGISTRY, ENV_REGISTRY, TRANSPORT_REGISTRY


def _obs_to_tensor(obs: np.ndarray) -> torch.Tensor:
    # [N, H, W, 3] -> [N, 3, H, W] float32
    return torch.from_numpy(np.transpose(obs, (0, 3, 1, 2)).astype(np.float32))


@dataclass
class DatasetBundle:
    factual_obs0: torch.Tensor
    factual_act: torch.Tensor
    factual_obs1: torch.Tensor
    factual_rd0: torch.Tensor
    factual_rd1: torch.Tensor
    factual_s0: np.ndarray
    fork_ids: np.ndarray
    fork_obs0: torch.Tensor
    fork_a: torch.Tensor
    fork_b: torch.Tensor
    fork_obs_a: torch.Tensor
    fork_obs_b: torch.Tensor
    fork_rd0: torch.Tensor
    fork_rd_a: torch.Tensor
    fork_rd_b: torch.Tensor
    test_ids: np.ndarray
    test_obs0: torch.Tensor
    test_a: torch.Tensor
    test_b: torch.Tensor
    test_obs_a: torch.Tensor
    test_obs_b: torch.Tensor
    test_rd0: torch.Tensor
    test_rd_a: torch.Tensor
    test_rd_b: torch.Tensor


def collect_disjoint_datasets(
    env,
    n_factual: int,
    n_forks: int,
    n_test_parents: int,
    seed: int = 0,
) -> DatasetBundle:
    """Collect strictly disjoint factual, fork, and test splits with tracked parent IDs."""
    rng = np.random.default_rng(seed)

    # 1. Unpaired factual transitions
    f_obs0, f_act, f_obs1, f_rd0, f_rd1, f_s0 = [], [], [], [], [], []
    for _ in range(n_factual):
        s0 = env.reset(rng)
        obs0 = env.render(s0, rng=rng)
        rd0 = env.extract_readout(s0)
        a = env.sample_action(rng, s0)
        eps = env.sample_disturbance(rng, s0)
        out = env.step_with_disturbance(a, eps, render_rng=rng)
        f_obs0.append(obs0)
        f_act.append(a)
        f_obs1.append(out.obs)
        f_rd0.append(rd0)
        f_rd1.append(out.readout)
        f_s0.append(s0)

    # 2. Coupled forks (IDs: 0 .. n_forks - 1)
    k_obs0, k_a, k_b, k_oa, k_ob, k_rd0, k_ra, k_rb = [], [], [], [], [], [], [], []
    parents = []
    for _ in range(n_forks):
        fk = env.sample_coupled_fork(rng)
        parents.append(fk.parent_state)
        k_obs0.append(fk.parent_obs)
        k_a.append(fk.action_a)
        k_b.append(fk.action_b)
        k_oa.append(fk.outcome_a.obs)
        k_ob.append(fk.outcome_b.obs)
        k_rd0.append(fk.parent_readout)
        k_ra.append(fk.outcome_a.readout)
        k_rb.append(fk.outcome_b.readout)

    # 3. Held-out test parents (IDs: n_forks .. n_forks + n_test_parents - 1)
    t_obs0, t_a, t_b, t_oa, t_ob, t_rd0, t_ra, t_rb = [], [], [], [], [], [], [], []
    test_parents = []
    for _ in range(n_test_parents):
        fk = env.sample_coupled_fork(rng)
        test_parents.append(fk.parent_state)
        t_obs0.append(fk.parent_obs)
        t_a.append(fk.action_a)
        t_b.append(fk.action_b)
        t_oa.append(fk.outcome_a.obs)
        t_ob.append(fk.outcome_b.obs)
        t_rd0.append(fk.parent_readout)
        t_ra.append(fk.outcome_a.readout)
        t_rb.append(fk.outcome_b.readout)

    assert_disjoint_parents(factual=f_s0, forks=parents, test=test_parents)
    if len({tuple(state) for state in parents}) != len(parents):
        raise ValueError("Duplicated fork parent")
    return DatasetBundle(
        factual_obs0=_obs_to_tensor(np.stack(f_obs0)),
        factual_act=torch.tensor(np.stack(f_act), dtype=torch.float32),
        factual_obs1=_obs_to_tensor(np.stack(f_obs1)),
        factual_rd0=torch.tensor(np.stack(f_rd0), dtype=torch.float32),
        factual_rd1=torch.tensor(np.stack(f_rd1), dtype=torch.float32),
        factual_s0=np.stack(f_s0),
        fork_ids=np.arange(0, n_forks, dtype=np.int64),
        fork_obs0=_obs_to_tensor(np.stack(k_obs0)),
        fork_a=torch.tensor(np.stack(k_a), dtype=torch.float32),
        fork_b=torch.tensor(np.stack(k_b), dtype=torch.float32),
        fork_obs_a=_obs_to_tensor(np.stack(k_oa)),
        fork_obs_b=_obs_to_tensor(np.stack(k_ob)),
        fork_rd0=torch.tensor(np.stack(k_rd0), dtype=torch.float32),
        fork_rd_a=torch.tensor(np.stack(k_ra), dtype=torch.float32),
        fork_rd_b=torch.tensor(np.stack(k_rb), dtype=torch.float32),
        test_ids=np.arange(n_forks, n_forks + n_test_parents, dtype=np.int64),
        test_obs0=_obs_to_tensor(np.stack(t_obs0)),
        test_a=torch.tensor(np.stack(t_a), dtype=torch.float32),
        test_b=torch.tensor(np.stack(t_b), dtype=torch.float32),
        test_obs_a=_obs_to_tensor(np.stack(t_oa)),
        test_obs_b=_obs_to_tensor(np.stack(t_ob)),
        test_rd0=torch.tensor(np.stack(t_rd0), dtype=torch.float32),
        test_rd_a=torch.tensor(np.stack(t_ra), dtype=torch.float32),
        test_rd_b=torch.tensor(np.stack(t_rb), dtype=torch.float32),
    )


def split_fork_indices(fork_ids: np.ndarray, val_frac: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
    """Strict 85/15 fork-only train/val split with zero test leakage."""
    n = len(fork_ids)
    if not 0 < val_frac < 1 or n < 2 or len(np.unique(fork_ids)) != n:
        raise ValueError("Expected distinct IDs, at least two forks and 0 < val_frac < 1")
    n_val = max(1, int(round(n * val_frac)))
    n_train = max(1, n - n_val)
    return fork_ids[:n_train], fork_ids[n_train:]


def resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def run_experiment(cfg: Dict[str, Any], fast_smoke: bool = False) -> ResultRecord:
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(str(cfg.get("device", "auto")))

    env_cfg = cfg["env"]
    env = ENV_REGISTRY.build(env_cfg["name"], **env_cfg.get("kwargs", {}))

    data_cfg = cfg.get("data", {})
    n_fact = 128 if fast_smoke else int(data_cfg.get("n_factual_train", 2048))
    n_forks = 40 if fast_smoke else int(data_cfg.get("n_forks", 256))
    n_test = 32 if fast_smoke else int(data_cfg.get("n_test_parents", 128))
    try:
        data = collect_disjoint_datasets(env, n_factual=n_fact, n_forks=n_forks, n_test_parents=n_test, seed=seed)
    finally:
        if hasattr(env, "close"):
            env.close()

    # Anti-leakage guard
    train_fork_ids, val_fork_ids = split_fork_indices(data.fork_ids, float(data_cfg.get("fork_val_frac", 0.15)))
    assert set(train_fork_ids).isdisjoint(set(val_fork_ids))
    assert set(data.fork_ids).isdisjoint(set(data.test_ids))

    wm = VisualJEPAWorldModel(
        encoder_name=cfg["encoder"]["name"],
        encoder_kwargs=cfg["encoder"].get("kwargs", {}),
        regularizer_name=cfg["regularizer"]["name"],
        regularizer_kwargs=cfg["regularizer"].get("kwargs", {}),
        action_dim=env.action_dim,
        readout_dim=env.readout_dim,
        geometry=cfg.get("geometry", {}).get("name"),
    ).to(device)

    train_cfg = cfg.get("train", {})
    wm_epochs = 2 if fast_smoke else int(train_cfg.get("wm_epochs", 15))
    tr_epochs = 4 if fast_smoke else int(train_cfg.get("transport_epochs", 30))
    ctrl_epochs = 3 if fast_smoke else int(train_cfg.get("controller_epochs", 25))
    bsz = int(train_cfg.get("batch_size", 64))
    lr = float(train_cfg.get("lr", 1e-3))

    # Stage 1: Train Visual JEPA World Model on unpaired factual transitions
    wm_opt = torch.optim.AdamW(wm.parameters(), lr=lr, weight_decay=1e-4)
    f_loader = DataLoader(
        TensorDataset(data.factual_obs0, data.factual_act, data.factual_obs1, data.factual_rd0, data.factual_rd1),
        batch_size=bsz,
        shuffle=True,
    )
    wm.train()
    for _ in range(wm_epochs):
        for o0, act, o1, r0, r1 in f_loader:
            o0, act, o1, r0, r1 = o0.to(device), act.to(device), o1.to(device), r0.to(device), r1.to(device)
            wm_opt.zero_grad()
            losses = wm.compute_factual_loss(o0, act, o1, r0, r1)
            losses["total"].backward()
            wm_opt.step()

    # Freeze world model and cache fork/test latents & factual predictions (Readout space)
    wm.eval()
    with torch.no_grad():
        z_fact = wm.encode(data.factual_obs0.to(device)).cpu().numpy()
        mcc = compute_mcc_spearman(z_fact, data.factual_s0)

        def _extract_bundle(o0, a, b, rd_a, rd_b):
            z0 = wm.encode(o0.to(device))
            a_t, b_t = a.to(device), b.to(device)
            mu_a, sig_a = wm.predict_readout_from_latent(z0, a_t)
            mu_b, sig_b = wm.predict_readout_from_latent(z0, b_t)
            return z0, a_t, b_t, rd_a.to(device), rd_b.to(device), mu_a, mu_b, sig_a, sig_b

        fk_z0, fk_a, fk_b, fk_ya, fk_yb, fk_mua, fk_mub, fk_siga, fk_sigb = _extract_bundle(
            data.fork_obs0, data.fork_a, data.fork_b, data.fork_rd_a, data.fork_rd_b
        )
        ts_z0, ts_a, ts_b, ts_ya, ts_yb, ts_mua, ts_mub, ts_siga, ts_sigb = _extract_bundle(
            data.test_obs0, data.test_a, data.test_b, data.test_rd_a, data.test_rd_b
        )

    # Stage 2: Select lambda_lin strictly on internal 85/15 fork split & train transport head
    tr_cfg = cfg["transport"]
    tr_kwargs = dict(tr_cfg.get("kwargs", {}))
    lambda_grid: List[float] = [1e-3] if fast_smoke else list(tr_kwargs.pop("lambda_lin_grid", [1e-4, 1e-3, 1e-2]))
    lambda_nl = float(tr_kwargs.pop("lambda_nl", 1e-3))

    tr_idx = torch.tensor(train_fork_ids, dtype=torch.long, device=device)
    va_idx = torch.tensor(val_fork_ids, dtype=torch.long, device=device)

    best_val = float("inf")
    best_transport = None
    best_lambda = lambda_grid[0]

    for lam in lambda_grid:
        model_t = TRANSPORT_REGISTRY.build(
            tr_cfg["name"],
            target_dim=env.readout_dim,
            latent_dim=wm.latent_dim,
            action_dim=env.action_dim,
            **tr_kwargs,
        ).to(device)
        if isinstance(model_t, DenoisedHMI0):
            with torch.no_grad():
                z = torch.as_tensor(z_fact, device=device)
                a = data.factual_act.to(device)
                bank = torch.stack([wm.predict_readout_from_latent(z, a.roll(j, 0))[1] for j in range(16)], 1)
                model_t.fit_floor(z, bank)
        if hasattr(model_t, "compute_symmetric_loss"):
            opt_t = torch.optim.AdamW(model_t.parameters(), lr=lr)
            model_t.train()
            for _ in range(tr_epochs):
                opt_t.zero_grad()
                l_out = model_t.compute_symmetric_loss(
                    fk_z0[tr_idx], fk_a[tr_idx], fk_b[tr_idx],
                    fk_ya[tr_idx], fk_yb[tr_idx],
                    fk_mua[tr_idx], fk_mub[tr_idx],
                    fk_siga[tr_idx], fk_sigb[tr_idx],
                    lambda_lin=lam, lambda_nl=lambda_nl,
                )
                l_out["total"].backward()
                opt_t.step()
            model_t.eval()
            with torch.no_grad():
                val_r = fk_ya[va_idx] - fk_mua[va_idx]
                val_pred, _ = model_t(
                    fk_mub[va_idx], fk_z0[va_idx], fk_a[va_idx], fk_b[va_idx], val_r, fk_siga[va_idx], fk_sigb[va_idx]
                )
                val_mse = float(((val_pred - fk_yb[va_idx]) ** 2).mean().item())
        else:
            val_mse = 0.0

        if val_mse < best_val:
            best_val = val_mse
            best_transport = model_t
            best_lambda = lam

    assert best_transport is not None
    best_transport.eval()
    with torch.no_grad():
        ts_r_a = ts_ya - ts_mua
        cwm_pred = ts_mub + ts_r_a
        hmi_pred, hmi_info = best_transport(ts_mub, ts_z0, ts_a, ts_b, ts_r_a, ts_siga, ts_sigb)

        cf_r2_cwm = compute_cf_r2(cwm_pred.cpu().numpy(), ts_yb.cpu().numpy())
        cf_r2_hmi = compute_cf_r2(hmi_pred.cpu().numpy(), ts_yb.cpu().numpy())
        err_cwm = ((cwm_pred - ts_yb) ** 2).sum(dim=-1).cpu().numpy()
        err_fac = ((ts_mub - ts_yb) ** 2).sum(dim=-1).cpu().numpy()
        auroc_lvar = compute_auroc(hmi_info["l_var"].cpu().numpy(), (err_cwm > err_fac).astype(np.int64))

    # Stage 3. Use the configured direct controller and time the complete RGB policy.
    ctl = cfg.get("controller", {"name": "hmi_intact_direct"})
    mode = "feat" if ctl["name"] == "hmi_intact_subspace" else ctl.get("mode", "readout")
    controller = CONTROLLER_REGISTRY.build(
        ctl["name"], target_dim=wm.latent_dim if mode == "feat" else env.readout_dim,
        action_dim=env.action_dim, action_limit=env.action_limit, **ctl.get("kwargs", {}),
    ).to(device)
    actor = getattr(controller, "factual_actor", getattr(controller, "actor", controller))
    with torch.no_grad():
        if mode == "feat":
            start, following = torch.as_tensor(z_fact, device=device), wm.encode(data.factual_obs1.to(device))
            parent = fk_z0
            fk_ya, fk_yb = wm.encode(data.fork_obs_a.to(device)), wm.encode(data.fork_obs_b.to(device))
            fk_mua, fk_siga = wm.predict_latent(fk_z0, fk_a)
            fk_mub, fk_sigb = wm.predict_latent(fk_z0, fk_b)
        else:
            start, following = data.factual_rd0, data.factual_rd1
            parent = data.fork_rd0.to(device)
    opt_fac = torch.optim.AdamW(actor.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(start.cpu(), following.cpu(), data.factual_act), batch_size=bsz, shuffle=True)
    for _ in range(ctrl_epochs):
        for y0, y1, act in loader:
            opt_fac.zero_grad()
            loss = actor.factual_loss(y0.to(device), y1.to(device), act.to(device))
            loss.backward()
            opt_fac.step()
    actor.requires_grad_(False)
    if hasattr(controller, "compute_fork_loss"):
        opt_corr = torch.optim.AdamW([p for p in controller.parameters() if p.requires_grad], lr=lr)
        for _ in range(ctrl_epochs):
            opt_corr.zero_grad()
            loss = controller.compute_fork_loss(
                parent[tr_idx], fk_a[tr_idx], fk_b[tr_idx], fk_ya[tr_idx], fk_yb[tr_idx],
                (fk_ya-fk_mua)[tr_idx], (fk_yb-fk_mub)[tr_idx], fk_siga[tr_idx], fk_sigb[tr_idx],
            )
            loss["total"].backward()
            opt_corr.step()

    policy = CounterfactualPolicy(wm, controller=controller, readout_mode=mode)
    inputs = tuple(x[:64].to(device) for x in (data.test_obs0, data.test_a, data.test_obs_a, data.test_obs_b))
    timing = policy.benchmark(inputs, n_warmup=5, n_iters=5 if fast_smoke else 20)

    record = ResultRecord(
        run_id=f"{env_cfg['name']}_{tr_cfg['name']}_s{seed}",
        env_name=env_cfg["name"],
        regime=str(env_cfg.get("kwargs", {}).get("regime", env_cfg.get("kwargs", {}).get("disturbance_mode", "default"))),
        encoder=cfg["encoder"]["name"],
        regularizer=cfg["regularizer"]["name"],
        transport=tr_cfg["name"],
        controller=cfg.get("controller", {}).get("name", "hmi_intact_direct"),
        readout_mode=mode,
        seed=seed,
        metrics={
            "mcc": mcc,
            "cf_r2_cwm": cf_r2_cwm,
            "cf_r2_hmi": cf_r2_hmi,
            "auroc_lvar": auroc_lvar if not np.isnan(auroc_lvar) else -1.0,
            **timing,
            "selected_lambda_lin": float(best_lambda),
        },
        meta={"device": str(device), "fast_smoke": fast_smoke},
    )

    out_dir = Path(cfg.get("eval", {}).get("output_dir", "runs/default"))
    store = ResultStore(out_dir / "metrics.jsonl")
    store.append(record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified HMI-JEPA training & evaluation pipeline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--fast-smoke", action="store_true")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    rec = run_experiment(cfg, fast_smoke=args.fast_smoke)
    print(f"[DONE] {rec.run_id}: {rec.metrics}")


if __name__ == "__main__":
    main()
