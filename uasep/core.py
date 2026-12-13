"""UASEP core: metrics, data split, error matrix and ensemble.

Faithful port of sections 2, 3 and 5 of UASEP.R (García-Aroca, Martínez-Mayoral,
Morales-Socuéllamos and Segura Heras). Variable names follow the R code.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

LEVELS = (0.80, 0.90, 0.95)
Q_LEVELS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0)

# Calibrated pools (Scenario 3, Table 5 of the paper)
POOL_YEARLY = list(range(1, 30)) + list(range(36, 41))
POOL_QUARTERLY = list(range(1, 30)) + list(range(36, 41)) + list(range(48, 52))
POOL_MONTHLY = list(range(2, 32)) + list(range(37, 41)) + list(range(48, 52))


def pool_for_period(period: str) -> list[int]:
    return {"YEARLY": POOL_YEARLY, "QUARTERLY": POOL_QUARTERLY,
            "MONTHLY": POOL_MONTHLY}.get(period.upper(), POOL_YEARLY)


def season_of(period: str) -> int:
    return {"QUARTERLY": 4, "MONTHLY": 12}.get(period.upper(), 1)


# ----------------------------------------------------------------------------
# 2. Metrics
# ----------------------------------------------------------------------------
def calc_smape(actual, pred) -> float:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    v = 200 * np.abs(a - p) / (np.abs(a) + np.abs(p) + 1e-10)
    return float(np.nanmean(v)) if np.any(~np.isnan(v)) else np.nan


def calc_rmse(actual, pred) -> float:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.sqrt(np.nanmean((a - p) ** 2)))


def mase_scale(insample, m: int) -> float:
    x = np.asarray(insample, float)
    lag = m if len(x) > m else 1
    d = np.abs(x[lag:] - x[:-lag])
    s = np.nanmean(d) if len(d) else np.nan
    return np.nan if (not np.isfinite(s) or s == 0) else float(s)


def calc_mase(actual, pred, insample, m: int) -> float:
    s = mase_scale(insample, m)
    if np.isnan(s):
        return np.nan
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.nanmean(np.abs(a - p)) / s)


def interval_metrics(actual, lower, upper, insample, m, level):
    alpha = 1 - level
    s = mase_scale(insample, m)
    a, lo, up = (np.asarray(v, float) for v in (actual, lower, upper))
    w = up - lo
    score = w + (2 / alpha) * (lo - a) * (a < lo) + (2 / alpha) * (a - up) * (a > up)
    return {"coverage": float(np.nanmean((a >= lo) & (a <= up))),
            "scaled_width": float(np.nanmean(w) / s), "msis": float(np.nanmean(score) / s)}


# ----------------------------------------------------------------------------
# 3. Data split
# ----------------------------------------------------------------------------
@dataclass
class Split:
    train1: np.ndarray          # T1
    train2: np.ndarray          # T1 + T2
    val: np.ndarray             # T2
    n_p: int
    period: str
    season: int
    start: tuple = (1, 1)       # (year, cycle) of train2[0], used for monthly dates


def split_series_simple(x, n_p: int, period: str, start=(1, 1)) -> Split:
    """Generic split (user series and M4): T1 = x[1:(n-h)], T2 = last h values."""
    x = np.asarray(x, float)
    n = len(x)
    return Split(train1=x[: n - n_p].copy(), train2=x.copy(), val=x[n - n_p:].copy(),
                 n_p=n_p, period=period.upper(), season=season_of(period), start=start)


def split_from_arrays(train1, train2, n_p, period, start=(1, 1)) -> Split:
    """Split given explicitly (used to reproduce the R split of M3 series exactly)."""
    t2 = np.asarray(train2, float)
    return Split(train1=np.asarray(train1, float), train2=t2, val=t2[-n_p:].copy(),
                 n_p=n_p, period=period.upper(), season=season_of(period), start=start)


# ----------------------------------------------------------------------------
# Error matrix (rows = configurations; columns = 6 measures on T1 and T2)
# ----------------------------------------------------------------------------
ERR_COLS = ["ID", "sMAPE_T1", "MASE_T1", "sMAPE_T2", "MASE_T2", "RMSE_T2", "OWA_T2"]


def error_matrix(ap: dict, p: Split) -> np.ndarray:
    tr1, val, m = p.train1, p.val, p.season
    E = np.full((51, 7), np.nan)
    E[:, 0] = np.arange(1, 52)
    P2 = ap["P2"]
    b_s = calc_smape(val, P2[0]) if not np.all(np.isnan(P2[0])) else np.nan
    b_m = calc_mase(val, P2[0], tr1, m) if not np.all(np.isnan(P2[0])) else np.nan
    for i in range(51):
        if np.all(np.isnan(P2[i])):
            continue
        fit = ap["FIT1"][i]
        if fit is not None and len(fit) > 0:
            fit = np.asarray(fit, float)
            y_al = tr1[-len(fit):] if len(fit) <= len(tr1) else tr1
            fit = fit[-len(y_al):]
            E[i, 1] = calc_smape(y_al, fit)
            E[i, 2] = calc_mase(y_al, fit, tr1, m)
        E[i, 3] = calc_smape(val, P2[i])
        E[i, 4] = calc_mase(val, P2[i], tr1, m)
        E[i, 5] = calc_rmse(val, P2[i])
        if not np.isnan(b_s) and not np.isnan(b_m) and b_s > 0 and b_m > 0:
            E[i, 6] = 0.5 * (E[i, 3] / b_s + E[i, 4] / b_m)
    return E


# ----------------------------------------------------------------------------
# Distribution fits of the distances (univariateML: mlexp, mlgamma, mlinvgamma)
# ----------------------------------------------------------------------------
class _MLFit:
    def __init__(self, name, dist, params, x):
        self.name, self.dist, self.params = name, dist, params
        ll = float(np.sum(dist.logpdf(x, *params)))
        k = 1 if name == "exp" else 2
        self.bic = -2 * ll + k * math.log(len(x)) if np.isfinite(ll) else math.inf

    def ppf(self, q):
        return float(self.dist.ppf(q, *self.params))


def _fit_exp(x):
    return _MLFit("exp", stats.expon, (0, float(np.mean(x))), x)


def _fit_gamma(x):
    a, loc, scale = stats.gamma.fit(x, floc=0)
    return _MLFit("gamma", stats.gamma, (a, 0, scale), x)


def _fit_invgamma(x):
    a, loc, scale = stats.invgamma.fit(x, floc=0)
    return _MLFit("invgamma", stats.invgamma, (a, 0, scale), x)


# ----------------------------------------------------------------------------
# 5. UASEP ensemble (online stage, Algorithm 2 of the paper)
# ----------------------------------------------------------------------------
@dataclass
class EnsembleResult:
    point_fc: np.ndarray
    ensembles: np.ndarray
    intervals: dict
    subset_sizes: list
    distrib: str
    var_cp1: float
    n_pool: int
    details: dict = field(default_factory=dict)


def _prcomp(X):
    """R prcomp(X, scale.=TRUE): returns scores, rotation, proportion of variance."""
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    rot = Vt.T
    scores = Z @ rot
    sdev = s / math.sqrt(max(1, X.shape[0] - 1))
    prop = sdev ** 2 / np.sum(sdev ** 2)
    return scores, rot, prop


def uasep_ensemble(ap: dict, p: Split, pool, E_full=None, w1_def="abs_score",
                   dist_def="pca", threshold_def="parametric") -> EnsembleResult | None:
    h = p.n_p
    if E_full is None:
        E_full = error_matrix(ap, p)
    E = E_full[np.asarray(pool) - 1]
    E = E[~np.isnan(E).any(axis=1)]
    # drop configurations with identical errors (R: !duplicated(E[, -1]))
    _, first = np.unique(E[:, 1:], axis=0, return_index=True)
    E = E[np.sort(first)]
    if E.shape[0] <= 2:
        return None

    if dist_def == "pca":
        scores, rot, prop = _prcomp(E[:, 1:7])
        cp1, cp2 = scores[:, 0], scores[:, 1]
        s1 = rot[2:6, 0].sum()     # loadings of the validation measures (T2) on PC1
        s2 = rot[0:2, 1].sum()     # loadings of the in-sample measures (T1) on PC2
        ref1 = cp1.max() if s1 < 0 else cp1.min()
        ref2 = cp2.min() if s2 > 0 else cp2.max()
        var1 = float(prop[0])
        dist = np.abs(cp1 - ref1) if var1 > 0.80 else np.abs(cp1 - ref1) + np.abs(cp2 - ref2)
    else:
        cp1 = cp2 = np.full(E.shape[0], np.nan)
        var1 = np.nan
        dist = E[:, 3] - E[:, 3].min()
    dist = np.where(dist < 0.001, 0.001, dist)

    fits = []
    for f in (_fit_exp, _fit_gamma, _fit_invgamma):
        try:
            fits.append(f(dist))
        except Exception:
            fits.append(None)
    bics = [f.bic if f is not None else math.inf for f in fits]
    k_best = int(np.argmin(bics))
    obj = fits[k_best]
    distrib = ["exp", "gamma", "invgamma"][k_best]

    nQ = len(Q_LEVELS)
    ENS3 = np.full((h, 3 * nQ), np.nan)
    ENS2 = np.full((h, 3 * nQ), np.nan)
    subset_size, weights, thresholds = [], {}, []
    P2, P3 = ap["P2"], ap["P3"]
    k = 0
    for q in Q_LEVELS:
        if threshold_def == "parametric":
            try:
                lim = obj.ppf(q)
            except Exception:
                lim = math.inf
        else:
            lim = float(np.quantile(dist, q))
        thresholds.append(lim)
        sel = dist <= lim
        if not sel.any():
            sel = np.zeros(len(dist), bool)
            sel[0] = True
        K = E[sel]
        subset_size.append(int(sel.sum()))
        sm1 = np.maximum(K[:, 1], 0.001)
        sm2 = np.maximum(K[:, 3], 0.001)
        w1 = np.abs(cp1[sel]) if (w1_def == "abs_score" and dist_def == "pca") else 1 / dist[sel]
        if w1.sum() == 0:
            w1 = np.ones(len(K))
        W = np.column_stack([w1 / w1.sum(), (1 / sm1) / np.sum(1 / sm1), (1 / sm2) / np.sum(1 / sm2)])
        ids = K[:, 0].astype(int) - 1
        weights[f"{round(100 * q)}%"] = {"ID": ids + 1, "w1": W[:, 0], "w2": W[:, 1], "w3": W[:, 2]}
        for w in range(3):
            ENS3[:, k] = P3[ids].T @ W[:, w]
            ENS2[:, k] = P2[ids].T @ W[:, w]
            k += 1
    med3 = np.median(ENS3, axis=1)
    med2 = np.median(ENS2, axis=1)

    # Diagnostic intervals
    e2 = p.val - med2
    u = np.abs(e2) / np.sqrt(np.arange(1, h + 1))
    intervals = {}
    for lv in LEVELS:
        a = (1 - lv) / 2
        intervals[f"band_{round(100 * lv)}"] = np.vstack([
            _rquantile(ENS3, a), _rquantile(ENS3, 1 - a)])
        hw = _rquantile_vec(u, lv) * np.sqrt(np.arange(1, h + 1))
        intervals[f"empirical_{round(100 * lv)}"] = np.vstack([med3 - hw, med3 + hw])

    details = {"E": E, "CP1": cp1, "CP2": cp2, "DIST": dist,
               "bic": dict(zip(["exp", "gamma", "invgamma"], bics)),
               "thresholds": thresholds, "weights": weights,
               "ensembles_T2": ENS2, "point_fc_T2": med2}
    return EnsembleResult(point_fc=med3, ensembles=ENS3, intervals=intervals,
                          subset_sizes=subset_size, distrib=distrib, var_cp1=var1,
                          n_pool=int(E.shape[0]), details=details)


def _rquantile(M, q):
    """R quantile(type=7) along rows."""
    return np.quantile(M, q, axis=1)


def _rquantile_vec(v, q):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return float(np.quantile(v, q)) if len(v) else np.nan
