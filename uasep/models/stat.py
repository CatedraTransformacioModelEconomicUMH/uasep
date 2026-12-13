"""Configurations built on existing Python libraries.

* ETS and ARIMA: statsforecast (ports of forecast::ets and forecast::auto.arima,
  including the opt.crit options of ets).
* TBATS: statsforecast AutoTBATS (port of forecast::tbats).
* ADAM: smooth (official Python version of the R package by I. Svetunkov).
* STL: statsmodels STL decomposition + ETS / ARIMA / thetaf on the adjusted series
  (forecast::stlf).
* THieF: temporal hierarchies with thetaf and variance-scaling reconciliation
  (thief::thief(usemodel = "theta", comb = "mse")).
"""
from __future__ import annotations

import warnings

import numpy as np

from .theta import thetaf


def naive(y, h):
    y = np.asarray(y, float)
    return {"fitted": np.r_[np.nan, y[:-1]], "mean": np.full(h, y[-1])}


def snaive(y, m, h):
    y = np.asarray(y, float)
    if len(y) <= m:
        return naive(y, h)
    return {"fitted": np.r_[np.full(m, np.nan), y[:-m]], "mean": np.resize(y[-m:], h)}


def ets(y, m, h, period, crit, damped):
    from statsforecast.ets import ets_f, forecast_ets
    model = "ZZN" if period in ("YEARLY", "OTHER") else "ZZZ"
    mod = ets_f(np.asarray(y, float), m=m, model=model, damped=damped, opt_crit=crit)
    fc = forecast_ets(mod, h)
    return {"fitted": np.asarray(fc["fitted"], float), "mean": np.asarray(fc["mean"], float)}


def arima(y, m, h, period, ic):
    from statsforecast.models import AutoARIMA
    seasonal = period not in ("YEARLY", "OTHER")
    mod = AutoARIMA(season_length=m if seasonal else 1, ic=ic, approximation=True,
                    allowdrift=False, seasonal=seasonal)
    mod.fit(np.asarray(y, float))
    return {"fitted": np.asarray(mod.predict_in_sample()["fitted"], float),
            "mean": np.asarray(mod.predict(h)["mean"], float)}


def tbats(y, m, h):
    from statsforecast.models import AutoTBATS
    mod = AutoTBATS(season_length=m)
    mod.fit(np.asarray(y, float))
    f = np.asarray(mod.predict(h)["mean"], float)
    f[np.isnan(f) | (f < 0)] = 1
    return {"fitted": np.asarray(mod.predict_in_sample()["fitted"], float), "mean": f}


def adam(y, m, h):
    from smooth import AutoADAM
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = AutoADAM(model="ZXZ", lags=[m] if m > 1 else [1])
        mod.fit(np.asarray(y, float))
        fc = mod.predict(h=h)
    mean = np.asarray(getattr(fc, "mean", fc), float).ravel()[:h]
    return {"fitted": np.asarray(mod.fitted, float).ravel(), "mean": mean}


def _stl(y, m):
    from statsmodels.tsa.seasonal import STL
    res = STL(np.asarray(y, float), period=m, seasonal=11, seasonal_deg=0, robust=True).fit(inner_iter=1, outer_iter=15)
    return res.seasonal


def stlf(y, m, h, method):
    y = np.asarray(y, float)
    seas = _stl(y, m)
    sa = y - seas
    if method == "ets":
        from statsforecast.ets import ets_f, forecast_ets
        mod = ets_f(sa, m=1, model="ZZN", allow_multiplicative_trend=True)
        fc = forecast_ets(mod, h)
        fit_sa, mean_sa = fc["fitted"], fc["mean"]
    elif method == "arima":
        from statsforecast.models import AutoARIMA
        mod = AutoARIMA(season_length=m)
        mod.fit(sa)
        fit_sa, mean_sa = mod.predict_in_sample()["fitted"], mod.predict(h)["mean"]
    else:
        fc = thetaf(sa, m, h)
        fit_sa, mean_sa = fc["fitted"], fc["mean"]
    return {"fitted": np.asarray(fit_sa, float) + seas,
            "mean": np.asarray(mean_sa, float) + np.resize(seas[-m:], h)}


def thief_theta(y, m, h):
    """thief(y, m, h, usemodel = "theta", comb = "mse")."""
    y = np.asarray(y, float)
    n = len(y)
    if n < 2 * m:
        raise ValueError("I need at least 2 periods of data")
    ks = [k for k in range(1, m + 1) if m % k == 0 and k <= n]
    years = int(np.ceil(h / m))
    fcs, fits, mses = {}, {}, {}
    for k in ks:
        start = n % k
        nk = n // k
        agg = y[start:start + k * nk].reshape(nk, k).sum(1)
        freq = m // k
        Hk = freq * years
        fc = thetaf(agg, freq, Hk)
        resid = agg - fc["fitted"]
        mses[k] = float(np.nanmean(resid ** 2))
        nfull = (len(agg) // freq) * freq
        fcs[k] = np.asarray(fc["mean"], float)
        fits[k] = np.asarray(fc["fitted"], float)[len(agg) - nfull:]
    # Summing matrix: rows = all levels (most aggregated first), cols = m bottom periods
    rows, w = [], []
    for k in sorted(ks, reverse=True):
        for j in range(m // k):
            r = np.zeros(m); r[j * k:(j + 1) * k] = 1
            rows.append(r); w.append(mses[k])
    S = np.array(rows)
    Winv = np.diag(1 / np.asarray(w))
    G = np.linalg.solve(S.T @ Winv @ S, S.T @ Winv)

    def reconcile(series_by_k, nyears):
        out = []
        for yr in range(nyears):
            f = np.concatenate([series_by_k[k][yr * (m // k):(yr + 1) * (m // k)]
                                for k in sorted(ks, reverse=True)])
            out.append(G @ f)
        return np.concatenate(out)

    mean = reconcile(fcs, years)[:h]
    nyears_fit = min(len(fits[k]) // (m // k) for k in ks)
    fit_series = {k: fits[k][-nyears_fit * (m // k):] for k in ks}
    fitted = reconcile(fit_series, nyears_fit)
    fitted = np.r_[np.full(n - len(fitted), np.nan), fitted]
    return {"fitted": fitted, "mean": mean}
