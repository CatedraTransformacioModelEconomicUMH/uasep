"""Neural configurations.

* GRNN: port of tsfgrnn::grnn_forecasting(y, h, transform) with automatic lags,
  sigma optimised by rolling origin and recursive strategy (Martínez et al.).
  No Python implementation of tsfgrnn exists.
* NNAR: forecast::nnetar(y, p = 1, scale.inputs = TRUE), 20 averaged networks,
  fitted with scikit-learn (nnet is not available in Python).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import optimize

from .rutils import r_acf


# ----------------------------------------------------------------------------
# GRNN (tsfgrnn)
# ----------------------------------------------------------------------------
def _pacf(y, nlags):
    from statsmodels.tsa.stattools import pacf
    return pacf(y, nlags=nlags, method="ywm")[1:]


def _examples(ts, lags_dec, transform):
    maxlag = lags_dec[0]
    n = len(ts)
    rows = n - maxlag
    if rows < 1:
        raise ValueError("Impossible to create one example")
    idx = np.arange(maxlag, n)
    P = np.column_stack([ts[idx - l] for l in lags_dec])
    T = ts[idx].astype(float)
    if transform == "multiplicative":
        mu = P.mean(1)
        P = P / mu[:, None]; T = T / mu
    elif transform == "additive":
        mu = P.mean(1)
        P = P - mu[:, None]; T = T - mu
    return P, T


def _regress(sigma, P, T, ex):
    w = np.exp(-1 / (2 * sigma ** 2) * np.sum((P - ex) ** 2, axis=1))
    s = w.sum()
    w = np.full(len(w), 1 / len(w)) if s == 0 else w / s
    return float(w @ T)


def _grnn_predict(ts, lags_dec, sigma, h, transform):
    P, T = _examples(ts, lags_dec, transform)
    vals = list(map(float, ts))
    out = np.empty(h)
    for k in range(h):
        ex = np.array([vals[len(vals) - l] for l in lags_dec])
        mu = ex.mean()
        if transform == "multiplicative":
            ex = ex / mu
        elif transform == "additive":
            ex = ex - mu
        p = _regress(sigma, P, T, ex)
        if transform == "multiplicative":
            p *= mu
        elif transform == "additive":
            p += mu
        out[k] = p
        vals.append(p)
    return out


def _rolling_rmse(ts, lags_dec, sigma, h, transform):
    errs = []
    for hor in range(1, h + 1):
        train, test = ts[:-hor], ts[-hor:]
        pred = _grnn_predict(train, lags_dec, sigma, hor, transform)
        errs.append(test - pred)
    e = np.concatenate(errs)
    return float(np.sqrt(np.mean(e ** 2)))


def grnn(y, m, h, transform="additive"):
    ts = np.asarray(y, float)
    if m > 1:
        lags = np.arange(1, m + 1)
    else:
        pa = _pacf(ts, min(len(ts) // 2 - 1, int(10 * np.log10(len(ts)))))
        lags = np.flatnonzero(pa > 2 / np.sqrt(len(ts))) + 1
        if len(lags) <= 1:
            lags = np.arange(1, 6)
    lags_dec = lags[::-1]
    res = optimize.minimize_scalar(lambda s: _rolling_rmse(ts, lags_dec, s, h, transform),
                                   bounds=(0, 1e6), method="bounded",
                                   options={"xatol": 1.2e-4})
    sigma = float(res.x)
    mean = _grnn_predict(ts, lags_dec, sigma, h, transform)
    # fitted (UASEP): rolling_origin(mod, h = n - season - 1)$predictions[, 1]
    H = max(1, len(ts) - m - 1)
    fitted = []
    for hor in range(H, 0, -1):
        train = ts[:-hor]
        try:
            fitted.append(_grnn_predict(train, lags_dec, sigma, 1, transform)[0])
        except ValueError:
            fitted.append(np.nan)
    return {"fitted": np.array(fitted), "mean": mean}


# ----------------------------------------------------------------------------
# NNAR (forecast::nnetar, p = 1)
# ----------------------------------------------------------------------------
def nnar(y, m, h, rng, repeats=20):
    from sklearn.neural_network import MLPRegressor
    x = np.asarray(y, float)
    n = len(x)
    center, scale = x.mean(), x.std(ddof=1)
    if scale == 0:
        raise ValueError("constant series")
    xx = (x - center) / scale
    P = 1 if m > 1 else 0
    lags = [1] + ([m] if (P > 0 and n >= m * P + 2 and m > 1) else [])
    lags = sorted(set(lags))
    maxlag = max(lags)
    X = np.column_stack([xx[maxlag - l:n - l] for l in lags])
    t = xx[maxlag:]
    size = int(np.round((len(lags) + 1) / 2))
    nets = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(repeats):
            net = MLPRegressor(hidden_layer_sizes=(max(size, 1),), activation="logistic",
                               solver="lbfgs", alpha=0.0, max_iter=100,
                               random_state=int(rng.integers(0, 2 ** 31 - 1)))
            net.fit(X, t)
            nets.append(net)
    fit_s = np.mean([nt.predict(X) for nt in nets], axis=0)
    fitted = np.r_[np.full(maxlag, np.nan), fit_s * scale + center]
    vals = list(xx)
    fc = np.empty(h)
    for k in range(h):
        row = np.array([[vals[len(vals) - l] for l in lags]])
        v = float(np.mean([nt.predict(row)[0] for nt in nets]))
        vals.append(v)
        fc[k] = v * scale + center
    return {"fitted": fitted, "mean": fc}
