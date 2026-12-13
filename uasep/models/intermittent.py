"""Croston / SBA / SBJ with optimised parameters and initial values.

Port of tsintermittent::crost(y, h, type, cost, init.opt = TRUE) (Kourentzes),
which has no Python equivalent with the same optimisation (cost functions and
optimised initial values).
"""
from __future__ import annotations

import numpy as np

from .theta import r_nelder_mead


def _crost_fit(data, w, init, type_):
    n = len(data)
    nzd = np.flatnonzero(data != 0)
    k = len(nzd)
    z = data[nzd]
    x = np.r_[nzd[0] + 1, np.diff(nzd)]
    zfit = np.empty(k); xfit = np.empty(k)
    zfit[0], xfit[0] = init
    a_d, a_i = (w[0], w[0]) if len(w) == 1 else (w[0], w[1])
    coeff = {"sba": 1 - a_i / 2, "sbj": 1 - a_i / (2 - a_i)}.get(type_, 1.0)
    for i in range(1, k):
        zfit[i] = zfit[i - 1] + a_d * (z[i] - zfit[i - 1])
        xfit[i] = xfit[i - 1] + a_i * (x[i] - xfit[i - 1])
    cc = coeff * zfit / xfit
    frc_in = np.full(n, np.nan)
    tv = np.r_[nzd + 2, n]                     # R: tv <- c(nzd + 1, n) (1-based)
    for i in range(k):
        if tv[i] <= n:
            frc_in[tv[i] - 1:min(tv[i + 1], n)] = cc[i]
    return frc_in, cc


def _cost(data, frc_in, cost):
    if cost in ("mse", "mae"):
        e = data - frc_in
        e = e[~np.isnan(e)]
        return float(np.mean(e ** 2) if cost == "mse" else np.mean(np.abs(e)))
    n = len(data)
    temp = np.cumsum(data) / np.arange(1, n + 1)
    nn = int(np.ceil(0.3 * n))
    temp[:nn] = temp[nn - 1]
    e = frc_in - temp
    e = e[~np.isnan(e)]
    return float(np.mean(np.abs(e)) if cost == "mar" else np.mean(e ** 2))


def crost(y, h, type_="croston", cost="mse", nop=2):
    data = np.asarray(y, float)
    if np.sum(data != 0) < 2:
        raise ValueError("Need at least two non-zero values")
    nzd = np.flatnonzero(data != 0)
    x = np.r_[nzd[0] + 1, np.diff(nzd)]
    init = np.array([data[nzd[0]], np.mean(x)])         # init = "mean"
    lb = np.r_[np.zeros(nop), 0, 1]
    ub = np.r_[np.ones(nop), data.max(), x.max()]

    def fn(p0):
        if np.any(p0 < lb) or np.any(p0 > ub):
            return 9e99
        return _cost(data, _crost_fit(data, p0[:nop], p0[nop:], type_)[0], cost)

    p = r_nelder_mead(fn, np.r_[np.full(nop, 0.05), init], maxit=2000)
    frc_in, cc = _crost_fit(data, p[:nop], p[nop:], type_)
    return {"fitted": frc_in, "mean": np.full(h, cc[-1])}
