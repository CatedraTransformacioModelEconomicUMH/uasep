"""UASEP — Unsupervised Automated Selection and Ensemble Prediction (Python version).

Python port of UASEP.R (García-Aroca, Martínez-Mayoral, Morales-Socuéllamos and
Segura Heras, "Robust Automated Ensemble Selection for Time Series Forecasting").
"""
from __future__ import annotations

import time

import numpy as np

from .core import (LEVELS, Q_LEVELS, calc_mase, calc_smape, error_matrix, pool_for_period,
                   split_series_simple, split_from_arrays, uasep_ensemble)
from .pool import CONFIG_NAMES, fit_pool

__all__ = ["forecast", "run_split", "CONFIG_NAMES"]


def run_split(p, seed=1, progress=None):
    pool = pool_for_period(p.period)
    t0 = time.perf_counter()
    ap = fit_pool(p, sorted(set([1] + pool)), seed=seed, progress=progress)
    E_full = error_matrix(ap, p)
    ens = uasep_ensemble(ap, p, pool, E_full=E_full)
    return {"ap": ap, "E_full": E_full, "ens": ens, "pool": pool,
            "time_s": time.perf_counter() - t0, "split": p}


def forecast(y, period: str, h: int, seed: int = 1, progress=None):
    """UASEP forecast of a user series (T1 = y[:-h], T2 = last h values, refit on all of y)."""
    y = np.asarray(y, float)
    p = split_series_simple(y, h, period)
    out = run_split(p, seed=seed, progress=progress)
    if out["ens"] is None:
        raise RuntimeError("Fewer than three valid configurations: UASEP cannot be computed.")
    return out
