"""Configuration pool (Table 1 of the paper: 51 configurations, 11 methods).

Numbering identical to fit_config() in UASEP.R.
"""
from __future__ import annotations

import time
import warnings

import numpy as np

from .models import intermittent, nn, stat, theta

ETS_CRIT = ["lik", "mse", "amse", "sigma", "mae"]
THETA_FUN = [theta.dotm, theta.dstm, theta.otm, theta.stm]
THETA_OPT = ["Nelder-Mead", "L-BFGS-B", "SANN"]
CROSTON = [("croston", "mae"), ("croston", "mse"), ("sba", "mae"), ("sba", "mse"),
           ("sbj", "mae"), ("sbj", "mse")]
CROSTON2 = [("croston", "mar"), ("croston", "msr"), ("sba", "mar"), ("sba", "msr"),
            ("sbj", "mar"), ("sbj", "msr")]

CONFIG_NAMES = {1: "Naive"}
for _i in range(2, 12):
    CONFIG_NAMES[_i] = f"ETS ({ETS_CRIT[(_i - 2) % 5]}{', amortiguado' if _i > 6 else ''})"
CONFIG_NAMES.update({12: "ARIMA automático (AIC)", 13: "ARIMA automático (BIC)",
                     14: "Theta optimizado (otm.arxiv)"})
for _i in range(15, 27):
    CONFIG_NAMES[_i] = (["Theta DOTM", "Theta DSTM", "Theta OTM", "Theta STM"][(_i - 15) // 3]
                        + f" ({THETA_OPT[(_i - 15) % 3]})")
CONFIG_NAMES[27] = "Theta estándar"
for _i in range(28, 34):
    CONFIG_NAMES[_i] = f"Croston {CROSTON[_i - 28][0].upper()} ({CROSTON[_i - 28][1]})"
for _i in range(41, 47):
    CONFIG_NAMES[_i] = f"Croston {CROSTON2[_i - 41][0].upper()} ({CROSTON2[_i - 41][1]})"
CONFIG_NAMES.update({34: "Prophet (aditivo)", 35: "Prophet (multiplicativo)",
                     36: "Red neuronal NNAR", 37: "TBATS", 38: "GRNN (aditiva)",
                     39: "GRNN (multiplicativa)", 40: "ADAM", 47: "Naive estacional",
                     48: "STL + ETS", 49: "STL + ARIMA", 50: "STL + Theta",
                     51: "Jerarquías temporales (THieF)"})


def fit_config(i: int, y, p, rng):
    """Fits configuration i to series y and forecasts p.n_p steps. None if it does not apply or fails."""
    h, period, m = p.n_p, p.period, p.season
    y = np.asarray(y, float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if i == 1:
                return stat.naive(y, h)
            if 2 <= i <= 11:
                return stat.ets(y, m, h, period, ETS_CRIT[(i - 2) % 5], True if i > 6 else None)
            if i in (12, 13):
                return stat.arima(y, m, h, period, ["aic", "bic"][i - 12])
            if i == 14:
                return theta.otm_arxiv(y, m, h)
            if 15 <= i <= 26:
                return THETA_FUN[(i - 15) // 3](y, m, h, THETA_OPT[(i - 15) % 3], rng=rng)
            if i == 27:
                return theta.stheta(y, m, h)
            if 28 <= i <= 33:
                t, c = CROSTON[i - 28]
                return intermittent.crost(y, h, t, c)
            if 41 <= i <= 46:
                t, c = CROSTON2[i - 41]
                return intermittent.crost(y, h, t, c)
            if i in (34, 35):
                return None          # Prophet: not in the calibrated pools
            if i == 36:
                return nn.nnar(y, m, h, rng)
            if i == 37:
                return stat.tbats(y, m, h)
            if i == 38:
                return nn.grnn(y, m, h, "additive")
            if i == 39:
                return nn.grnn(y, m, h, "multiplicative")
            if i == 40:
                return stat.adam(y, m, h)
            if i == 47:
                return stat.snaive(y, m, h)
            if m > 1:
                if i == 48:
                    return stat.stlf(y, m, h, "ets")
                if i == 49:
                    return stat.stlf(y, m, h, "arima")
                if i == 50:
                    return stat.stlf(y, m, h, "theta")
                if i == 51:
                    return stat.thief_theta(y, m, h)
            return None
    except Exception:
        return None


def fit_pool(p, configs, seed=1, progress=None):
    """Fits the pool on T1 (-> forecasts T2) and on T1+T2 (-> forecasts T3)."""
    h = p.n_p
    P2 = np.full((51, h), np.nan)
    P3 = np.full((51, h), np.nan)
    FIT1 = [None] * 51
    tcfg = np.full(51, np.nan)
    rng = np.random.default_rng(seed)
    configs = list(configs)
    for k, i in enumerate(configs):
        if progress:
            progress(k, len(configs), CONFIG_NAMES.get(i, str(i)))
        t0 = time.perf_counter()
        a1 = fit_config(i, p.train1, p, rng)
        a2 = fit_config(i, p.train2, p, rng) if a1 is not None else None
        tcfg[i - 1] = time.perf_counter() - t0
        ok = (a1 is not None and a2 is not None and len(a1["mean"]) >= h and len(a2["mean"]) >= h
              and np.all(np.isfinite(a1["mean"][:h])) and np.all(np.isfinite(a2["mean"][:h])))
        if ok:
            P2[i - 1] = a1["mean"][:h]
            P3[i - 1] = a2["mean"][:h]
            FIT1[i - 1] = np.asarray(a1["fitted"], float)
    if progress:
        progress(len(configs), len(configs), "")
    return {"P2": P2, "P3": P3, "FIT1": FIT1, "t_config": tcfg}
