"""Evaluation metrics, physics diagnostics, and Single-Source-of-Truth ResultStore."""

from .metrics import (
    compute_auroc,
    compute_cf_r2,
    compute_contact_quadrants,
    compute_mcc_spearman,
    compute_relative_risk_rho,
    measure_latency_ms,
)
from .result_store import ResultRecord, ResultStore

__all__ = [
    "compute_cf_r2",
    "compute_relative_risk_rho",
    "compute_mcc_spearman",
    "compute_auroc",
    "compute_contact_quadrants",
    "measure_latency_ms",
    "run_exact_2d_diagnostics",
    "ResultRecord",
    "ResultStore",
]


def run_exact_2d_diagnostics(*args, **kwargs):
    """Import lazily so running the diagnostics module via -m is warning-free."""
    from .physics_diagnostics import run_exact_2d_diagnostics as run
    return run(*args, **kwargs)
