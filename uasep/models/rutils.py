"""Small helpers that reproduce base-R / forecast behaviour."""
from __future__ import annotations

import numpy as np


def r_acf(y, lag_max):
    """stats::acf(y, lag.max)$acf[-1]: biased autocorrelations, lags 1..lag_max."""
    y = np.asarray(y, float)
    n = len(y)
    d = y - y.mean()
    c0 = np.dot(d, d) / n
    out = np.full(lag_max, np.nan)
    for k in range(1, min(lag_max, n - 1) + 1):
        out[k - 1] = np.dot(d[:-k], d[k:]) / n / c0
    return out


def r_decompose_seasonal(y, m, type_="multiplicative"):
    """stats::decompose(y, type)$seasonal (classical decomposition, positions from obs. 1)."""
    y = np.asarray(y, float)
    n = len(y)
    if m % 2 == 0:
        w = np.r_[0.5, np.ones(m - 1), 0.5] / m
    else:
        w = np.ones(m) / m
    k = len(w) // 2
    trend = np.full(n, np.nan)
    for t in range(k, n - k):
        trend[t] = np.dot(w, y[t - k:t + k + 1])
    det = y / trend if type_ == "multiplicative" else y - trend
    figure = np.array([np.nanmean(det[i::m]) for i in range(m)])
    figure = figure / figure.mean() if type_ == "multiplicative" else figure - figure.mean()
    return np.resize(figure, n)


def snaive_seasonal(seas, m, h):
    """snaive(y_decomp, h)$mean: repeat the last full cycle of the seasonal component."""
    last = np.asarray(seas, float)[-m:]
    return np.resize(last, h)


def ses_mse_fit(y, h):
    """forecast::ets(y, model = "ANN", opt.crit = "mse"): fitted, mean and alpha."""
    from statsforecast.ets import ets_f, forecast_ets
    y = np.asarray(y, float)
    if len(y) <= 2 + 4:          # forecast::ets "tiny data sets": HoltWintersZZ(beta = FALSE, gamma = FALSE)
        return _ses_holtwinters(y, h)
    mod = ets_f(y, m=1, model="ANN", opt_crit="mse")
    fc = forecast_ets(mod, h)
    alpha = float(mod["par"][0]) if np.ndim(mod["par"]) else float(mod["par"])
    return {"fitted": np.asarray(fc["fitted"], float), "mean": np.asarray(fc["mean"], float),
            "alpha": alpha}


def _ses_holtwinters(y, h):
    """Simple exponential smoothing with l0 = y[1] and alpha minimising the SSE (HoltWintersZZ)."""
    from scipy import optimize
    from scipy.signal import lfilter
    y = np.asarray(y, float)

    def levels(a):
        return lfilter([a], [1, -(1 - a)], y, zi=[(1 - a) * y[0]])[0]

    def sse(a):
        lv = levels(a)
        fit = np.r_[y[0], lv[:-1]]
        return float(np.sum((y - fit) ** 2))

    a = float(optimize.minimize_scalar(sse, bounds=(1e-4, 0.9999), method="bounded").x)
    lv = levels(a)
    return {"fitted": np.r_[y[0], lv[:-1]], "mean": np.full(h, lv[-1]), "alpha": a}
