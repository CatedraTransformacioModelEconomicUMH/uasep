"""Theta models.

* forecTheta (Fiorucci et al.): dotm, dstm, otm, stm (twoTL), stheta, otm.arxiv.
  Ported from forecTheta 3.0 because no Python library offers the three optimisers
  used by UASEP (Nelder-Mead, L-BFGS-B and SANN) nor otm.arxiv; statsforecast's
  Theta models follow the same paper but use a different optimiser and seasonal test.
* forecast::thetaf (Hyndman), used by the STL and THieF configurations.

Each function returns dict(fitted=..., mean=...).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize
from scipy.signal import lfilter

from .rutils import r_acf, r_decompose_seasonal, snaive_seasonal, ses_mse_fit


# ----------------------------------------------------------------------------
# Optimisers mimicking R's optim()
# ----------------------------------------------------------------------------
def r_nelder_mead(fn, x0, maxit=500):
    x0 = np.asarray(x0, float)
    size = 0.1 * np.max(np.abs(x0))
    if size == 0:
        size = 0.1
    simplex = np.vstack([x0] + [x0 + size * np.eye(len(x0))[j] for j in range(len(x0))])
    res = optimize.minimize(fn, x0, method="Nelder-Mead",
                            options={"initial_simplex": simplex, "maxfev": maxit,
                                     "xatol": 1e-10, "fatol": 1e-8 * (abs(fn(x0)) + 1e-8)})
    return res.x


def r_lbfgsb(fn, x0, lower, upper):
    res = optimize.minimize(fn, np.asarray(x0, float), method="L-BFGS-B",
                            bounds=list(zip(lower, upper)),
                            options={"eps": 1e-3, "ftol": 1e7 * np.finfo(float).eps,
                                     "gtol": 0.0, "maxiter": 100})
    return res.x


def r_sann(fn, x0, rng, maxit=10000, temp=10.0, tmax=10):
    """R's SANN (samin in optim.c): Gaussian Markov kernel, scale proportional to temperature."""
    E1 = 1.7182818
    big = 1.0e35
    p = np.asarray(x0, float).copy()
    pb = p.copy()
    y = fn(p)
    if not np.isfinite(y):
        y = big
    yb = y
    scale = 1.0 / temp
    its = 1
    while its < maxit:
        t = temp / math.log(its + E1)
        k = 1
        while k <= tmax and its < maxit:
            ptry = p + scale * t * rng.standard_normal(len(p))
            ytry = fn(ptry)
            if not np.isfinite(ytry):
                ytry = big
            dy = ytry - y
            if dy <= 0.0 or rng.random() < math.exp(-dy / t):
                p, y = ptry, ytry
                if y <= yb:
                    pb, yb = p.copy(), y
            its += 1
            k += 1
    return pb


# ----------------------------------------------------------------------------
# forecTheta: seasonal test and twoTL
# ----------------------------------------------------------------------------
def seasonal_test(y, fq):
    if fq < 3:
        return False
    xacf = r_acf(y, fq + 1)
    clim = 1.64 / math.sqrt(len(y)) * np.sqrt(np.cumsum(np.r_[1, 2 * xacf ** 2]))
    return bool(abs(xacf[fq - 1]) > clim[fq - 1])


def _deseasonalise(y, fq, s_type="multiplicative"):
    if fq >= 3 and seasonal_test(y, fq):
        seas = r_decompose_seasonal(y, fq, s_type)
        return (y / seas if s_type == "multiplicative" else y - seas), seas
    return y, None


def twoTL(y, fq, h, par_ini, lower, upper, opt_method, dynamic, estimation=True,
          rng=None, s_type="multiplicative"):
    y0 = np.asarray(y, float)
    if np.any(np.asarray(par_ini) < lower) or np.any(np.asarray(par_ini) > upper):
        raise ValueError("par_ini out of range")
    y, seas = _deseasonalise(y0, fq, s_type)
    n = len(y)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    idx = np.arange(1, n + 1)
    meanY = np.cumsum(y) / idx
    if dynamic:
        A = np.empty(n); B = np.empty(n)
        A[0], B[0] = y[0], 0.0
        for i in range(1, n):            # R: i = 1..n-1 (B[i+1], A[i+1])
            B[i] = ((i - 1) * B[i - 1] + 6 * (y[i] - meanY[i - 1]) / (i + 1)) / (i + 2)
            A[i] = meanY[i] - B[i] * (i + 2) / 2
    else:
        Bn = 6 * (2 * np.mean(idx * y) - (1 + n) * np.mean(y)) / (n ** 2 - 1)
        An = np.mean(y) - (n + 1) * Bn / 2
        A = np.full(n, An); B = np.full(n, Bn)

    cte = np.mean(np.abs(y))
    ii = np.arange(1, n)                    # i = 1..n-1 (R indices)

    def mu_of(par):
        ell0, alpha, theta = par[0], par[1], par[2]
        ell = lfilter([alpha], [1, -(1 - alpha)], y, zi=[(1 - alpha) * ell0])[0]
        mu = np.empty(n)
        mu[0] = y[0] if dynamic else ell0 + (1 - 1 / theta) * (A[0] + B[0])
        c = 1 - 1 / theta
        mu[1:] = ell[:-1] + c * (A[:-1] * (1 - alpha) ** ii + B[:-1] * (1 - (1 - alpha) ** (ii + 1)) / alpha)
        return mu, ell

    def sse(par):
        if np.any(par < lower) or np.any(par > upper):
            return 1e300
        mu, _ = mu_of(par)
        err = (y - mu) / cte
        return float(np.sum(err[2:] ** 2) if dynamic else np.sum(err ** 2))

    par = np.asarray(par_ini, float)
    if estimation:
        if opt_method == "Nelder-Mead":
            par = r_nelder_mead(sse, par)
        elif opt_method == "L-BFGS-B":
            par = r_lbfgsb(sse, par, lower, upper)
        elif opt_method == "SANN":
            par = r_sann(sse, par, rng if rng is not None else np.random.default_rng(1))

    mu, ell = mu_of(par)
    alpha, theta = par[1], par[2]
    # forecasts (computeForec = TRUE): continue the recursion with y = mu
    ell_i, meanY_i, A_i, B_i = ell[-1], meanY[-1], A[-1], B[-1]
    fc = np.empty(h)
    for j in range(h):
        i = n + j                       # R index i (from n to n+h-1)
        m_next = ell_i + (1 - 1 / theta) * (A_i * (1 - alpha) ** i + B_i * (1 - (1 - alpha) ** (i + 1)) / alpha)
        fc[j] = m_next
        new_meanY = (i * meanY_i + m_next) / (i + 1)
        if dynamic:
            B_i = ((i - 1) * B_i + 6 * (m_next - meanY_i) / (i + 1)) / (i + 2)
            A_i = new_meanY - B_i * (i + 2) / 2
        ell_i = alpha * m_next + (1 - alpha) * ell_i
        meanY_i = new_meanY
    fitted = mu
    if seas is not None:
        if s_type == "multiplicative":
            fitted = fitted * seas
            fc = fc * snaive_seasonal(seas, fq, h)
        else:
            fitted = fitted + seas
            fc = fc + snaive_seasonal(seas, fq, h)
    return {"fitted": fitted, "mean": fc, "par": par}


def dotm(y, fq, h, opt_method="Nelder-Mead", rng=None):
    y = np.asarray(y, float)
    return twoTL(y, fq, h, [y[0] / 2, 0.5, 2.0], [-1e10, 0.1, 1.0], [1e10, 0.99, 1e10],
                 opt_method, dynamic=True, rng=rng)


def dstm(y, fq, h, opt_method="Nelder-Mead", rng=None):
    y = np.asarray(y, float)
    return twoTL(y, fq, h, [y[0] / 2, 0.5, 2.0], [-1e10, 0.1, 1.99999], [1e10, 0.99, 2.00001],
                 opt_method, dynamic=True, rng=rng)


def otm(y, fq, h, opt_method="Nelder-Mead", rng=None):
    y = np.asarray(y, float)
    return twoTL(y, fq, h, [y[0] / 2, 0.5, 2.0], [-1e10, 0.1, 1.0], [1e10, 0.99, 1e10],
                 opt_method, dynamic=False, rng=rng)


def stm(y, fq, h, opt_method="Nelder-Mead", rng=None, par_ini=None, estimation=True):
    y = np.asarray(y, float)
    pi = [y[0] / 2, 0.5] if par_ini is None else list(par_ini)
    return twoTL(y, fq, h, pi + [2.0], [-1e10, 0.1, 1.99999], [1e10, 0.99, 2.00001],
                 opt_method, dynamic=False, estimation=estimation, rng=rng)


# ----------------------------------------------------------------------------
# expSmoot, stheta, otm.arxiv
# ----------------------------------------------------------------------------
def expSmoot(y, h, lower=(-1e10, 0.1), upper=(1e10, 0.99)):
    y = np.asarray(y, float)
    n = len(y)
    lower, upper = np.asarray(lower), np.asarray(upper)
    cte = np.mean(np.abs(y))

    def ssm(ell0, alpha):
        # mu[1] = ell0; ell[i] = ell[i-1] + alpha*(y[i]-mu[i]); mu[i] = ell[i-1]
        ell = lfilter([alpha], [1, -(1 - alpha)], y, zi=[(1 - alpha) * ell0])[0]
        mu = np.r_[ell0, ell[:-1]]
        return mu, ell

    def sse(par):
        if np.any(par < lower) or np.any(par > upper):
            return np.inf
        mu, _ = ssm(par[0], par[1])
        return float(np.sum(((y - mu) / cte) ** 2))

    maxn = min(10, n)
    t = np.arange(1, maxn + 1)
    slope, intercept = np.polyfit(t, y[:maxn], 1)
    par = r_nelder_mead(sse, [intercept, 0.5])
    mu, ell = ssm(par[0], par[1])
    return {"fitted": mu, "mean": np.full(h, ell[-1]), "par": par}


def stheta(y, fq, h):
    y = np.asarray(y, float)
    yd, _ = _deseasonalise(y, fq)
    n = len(yd)
    t = np.arange(n, dtype=float)
    b, a = np.polyfit(t, yd, 1)
    lin = a + b * t
    Z = lin + 2 * (yd - lin)
    X = expSmoot(Z, h)
    return stm(y, fq, h, par_ini=[X["par"][0] / 2, X["par"][1]], estimation=False)


def _otm_arxiv_core(y, h, theta):
    y = np.asarray(y, float)
    n = len(y)
    tt = np.arange(1, n + 1, dtype=float)
    b, a = np.polyfit(tt, y, 1)
    lin = a + b * tt
    lin_f = a + b * (n + np.arange(1, h + 1))
    Z = lin + theta * (y - lin)
    X = expSmoot(Z, h)
    omega = 1 - 1 / theta
    return {"fitted": omega * lin + (1 - omega) * X["fitted"],
            "mean": omega * lin_f + (1 - omega) * X["mean"]}


def _arxiv_deseason(y0, fq):
    n = len(y0)
    if fq in (4, 12):
        lag_max = int(math.floor(10 * math.log10(n)))
        xacf = r_acf(y0, max(lag_max, fq))
        clim = 1.64 / math.sqrt(n) * np.sqrt(np.cumsum(np.r_[1, 2 * xacf ** 2]))
        if abs(xacf[fq - 1]) > clim[fq - 1]:
            seas = r_decompose_seasonal(y0, fq, "multiplicative")
            return y0 / seas, seas
    return y0, None


def _otm_arxiv_fixed(y, fq, h, theta):
    """otm.arxiv with a given theta (as called inside groe): own seasonal test."""
    y = np.asarray(y, float)
    yy, seas = _arxiv_deseason(y, fq)
    out = _otm_arxiv_core(yy, h, theta)
    if seas is not None:
        out = {"fitted": out["fitted"] * seas, "mean": out["mean"] * snaive_seasonal(seas, fq, h)}
    return out


def _groe_sape(y, fq, h_theta, n1, m, H, p):
    n = len(y)
    if n1 >= n or n1 < 4 or m < 1 or H < 1 or p > 1 + (n - n1) // m or p <= 0:
        raise ValueError("groe: invalid parameters")
    total = 0.0
    i = 1
    while True:
        ni = n1 + (i - 1) * m
        n_pred = min(H, n - ni)
        train, test = y[:ni], y[ni:ni + n_pred]
        pred = _otm_arxiv_fixed(train, fq, n_pred, h_theta)["mean"]
        total += float(np.sum(np.abs(200 * (test - pred) / (np.abs(test) + np.abs(pred)))))
        if i < p and n1 + i * m < n:
            i += 1
        else:
            break
    return total


def otm_arxiv(y, fq, h):
    """otm.arxiv(y, h, s = NULL, g = "sAPE"), approach "c"."""
    y0 = np.asarray(y, float)
    n = len(y0)
    n1, m, H, p = n - h, h // 3, h, 3
    if n1 < 4:
        n1 = 4
    if p > 1 + (n - n1) // max(m, 1):
        raise ValueError("otm.arxiv: p too large")
    yy, seas = _arxiv_deseason(y0, fq)
    s = seas is not None
    thetas = np.arange(1, 5.01, 0.5)
    losses = [_groe_sape(yy, fq, th, n1, m, H, p) for th in thetas]
    theta = thetas[int(np.argmin(losses))]
    out = _otm_arxiv_core(yy, h, theta)
    if s:
        out = {"fitted": out["fitted"] * seas, "mean": out["mean"] * snaive_seasonal(seas, fq, h)}
    return out


# ----------------------------------------------------------------------------
# forecast::thetaf
# ----------------------------------------------------------------------------
def thetaf(y, m, h):
    y = np.asarray(y, float)
    n = len(y)
    seasonal = False
    if m > 1 and np.ptp(y) > 0 and n > 2 * m:
        r = r_acf(y, m)
        stat = math.sqrt((1 + 2 * np.sum(r[:-1] ** 2)) / n)
        seasonal = abs(r[m - 1]) / stat > 1.6448536269514722
    seas = None
    yy = y
    if seasonal:
        seas = r_decompose_seasonal(y, m, "multiplicative")
        if np.any(np.abs(seas) < 1e-4):
            seas = None
        else:
            yy = y / seas
    beta = np.polyfit(np.arange(n, dtype=float), yy, 1)[0]
    ses = ses_mse_fit(yy, h)
    alpha = max(1e-10, ses["alpha"])
    mean = ses["mean"] + beta / 2 * (np.arange(h) + (1 - (1 - alpha) ** n) / alpha)
    fitted = ses["fitted"]
    if seas is not None:
        mean = mean * snaive_seasonal(seas, m, h)
        fitted = fitted * seas
    return {"fitted": fitted, "mean": mean}
