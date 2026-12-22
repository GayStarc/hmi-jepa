"""Tri-axis causal & counterfactual evaluation metrics plus synchronized latency timing."""

from __future__ import annotations

import gc
import time
from typing import Callable, Dict, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
import torch


def compute_cf_r2(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Pooled physical CF R^2 (in percent, e.g. 92.7 for 92.7%)."""
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2) + 1e-12
    return float((1.0 - ss_res / ss_tot) * 100.0)


def compute_relative_risk_rho(y_pred: np.ndarray, y_true: np.ndarray, y_oracle: np.ndarray) -> float:
    """Relative counterfactual risk rho = E||Y_hat - Y||^2 / E||mu_oracle - Y||^2 (< 1 beats oracle)."""
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    yo = np.asarray(y_oracle, dtype=np.float64)
    num = np.mean(np.sum((yp - yt) ** 2, axis=-1))
    den = np.mean(np.sum((yo - yt) ** 2, axis=-1)) + 1e-12
    return float(num / den)


def compute_mcc_spearman(z: np.ndarray, s: np.ndarray) -> float:
    """Axis 1: Hungarian-matched absolute Spearman correlation (MCC) between latent z and true state s."""
    z_arr = np.asarray(z, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    dz = z_arr.shape[1]
    ds = s_arr.shape[1]
    corr = np.zeros((ds, dz), dtype=np.float64)
    for i in range(ds):
        for j in range(dz):
            if np.std(z_arr[:, j]) < 1e-10 or np.std(s_arr[:, i]) < 1e-10:
                corr[i, j] = 0.0
            else:
                val = spearmanr(s_arr[:, i], z_arr[:, j]).statistic
                corr[i, j] = 0.0 if np.isnan(val) else abs(float(val))
    row_ind, col_ind = linear_sum_assignment(-corr)
    return float(corr[row_ind, col_ind].mean())


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based ROC-AUC for violation detector L_hat_var."""
    sc = np.asarray(scores, dtype=np.float64).ravel()
    lb = np.asarray(labels, dtype=np.int64).ravel()
    pos = lb == 1
    neg = lb == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(sc)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(sc) + 1, dtype=np.float64)
    # Handle ties cleanly via average rank
    uniq, inv, counts = np.unique(sc, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for u_idx, cnt in enumerate(counts):
            if cnt > 1:
                mask = inv == u_idx
                ranks[mask] = np.mean(ranks[mask])
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_contact_quadrants(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    contact_factual: np.ndarray,
    contact_cf: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Stratify CF R^2 and RMSE across the 4 contact quadrants: No->No, Hit->No, No->Hit, Hit->Hit."""
    cf_a = np.asarray(contact_factual, dtype=bool)
    cf_b = np.asarray(contact_cf, dtype=bool)
    quads = {
        "no_to_no": (~cf_a) & (~cf_b),
        "hit_to_no": cf_a & (~cf_b),
        "no_to_hit": (~cf_a) & cf_b,
        "hit_to_hit": cf_a & cf_b,
    }
    out: Dict[str, Dict[str, float]] = {}
    for name, mask in quads.items():
        n = int(np.sum(mask))
        if n < 2:
            out[name] = {"n": n, "cf_r2": float("nan"), "rmse": float("nan")}
        else:
            yp, yt = y_pred[mask], y_true[mask]
            rmse = float(np.sqrt(np.mean(np.sum((yp - yt) ** 2, axis=-1))))
            out[name] = {"n": n, "cf_r2": compute_cf_r2(yp, yt), "rmse": rmse}
    return out


def measure_latency_ms(
    fn: Callable[[], torch.Tensor],
    device: torch.device,
    n_warmup: int = 24,
    n_iters: int = 50,
) -> Tuple[float, float]:
    """Synchronized mean and p95 latency in milliseconds (CUDA Events on GPU, perf_counter on CPU)."""
    if n_iters < 1 or n_warmup < 0:
        raise ValueError("Latency timing requires positive iterations and nonnegative warmup.")
    for _ in range(n_warmup):
        fn()

    enabled = gc.isenabled()
    gc.collect(0)
    gc.disable()
    try:
        times = []
        if device.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            stream = torch.cuda.current_stream(device)
            start.record(stream)
            end.record(stream)
            end.synchronize()
            for _ in range(n_iters):
                start.record(stream)
                fn()
                end.record(stream)
                end.synchronize()
                times.append(start.elapsed_time(end))
        else:
            for _ in range(n_iters):
                t0 = time.perf_counter()
                fn()
                times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if enabled:
            gc.enable()
    return float(np.mean(times)), float(np.percentile(times, 95))
