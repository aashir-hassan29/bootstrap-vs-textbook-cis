"""Confidence intervals for a population mean.

Every function works on a 2-D array X of shape (R, n): R independent samples
(one per row), each of size n.  That lets the simulation be fully vectorised.

Methods
-------
t           textbook Student-t interval      xbar +/- t_{1-a/2, n-1} * s / sqrt(n)
percentile  percentile bootstrap interval    quantiles of the B resampled means
bca         bias-corrected & accelerated bootstrap (Efron, 1987)
"""
import numpy as np
from scipy import stats

METHODS = ("t", "percentile", "bca")
_MAX_ELEMS = 20_000_000  # cap on (rows x B x n) held in memory at once


def t_interval(X, conf=0.95):
    """Textbook one-sample t interval, one per row of X."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    n = X.shape[1]
    xbar = X.mean(axis=1)
    s = X.std(axis=1, ddof=1)
    tcrit = stats.t.ppf(1 - (1 - conf) / 2, df=n - 1)
    half = tcrit * s / np.sqrt(n)
    return xbar - half, xbar + half


def bootstrap_means(X, B, rng):
    """B resampled means (with replacement) for every row of X -> shape (R, B)."""
    R, n = X.shape
    idx = rng.integers(0, n, size=(R, B, n), dtype=np.int32)
    return X[np.arange(R)[:, None, None], idx].mean(axis=2)


def row_quantile(boot, p):
    """Row-wise quantile with linear interpolation (same rule as np.quantile).
    p may be a scalar or an array with one probability per row."""
    R, B = boot.shape
    srt = np.sort(boot, axis=1)
    p = np.clip(np.broadcast_to(np.asarray(p, dtype=float), (R,)), 0.0, 1.0)
    pos = p * (B - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, B - 1)
    frac = pos - i0
    rows = np.arange(R)
    return srt[rows, i0] * (1 - frac) + srt[rows, i1] * frac


def percentile_from_boot(boot, conf=0.95):
    a = (1 - conf) / 2
    return row_quantile(boot, a), row_quantile(boot, 1 - a)


def bca_from_boot(X, boot, conf=0.95):
    """BCa interval for the mean.
    z0 = Phi^-1(share of bootstrap means below xbar)          (bias correction)
    a  = jackknife skewness  sum(d^3) / (6 * (sum d^2)^1.5)   (acceleration)
    where d_i = xbar - (mean of sample without observation i).
    """
    R, n = X.shape
    B = boot.shape[1]
    theta = X.mean(axis=1)
    prop = (boot < theta[:, None]).mean(axis=1) + 0.5 * (boot == theta[:, None]).mean(axis=1)
    prop = np.clip(prop, 1 / (2 * B), 1 - 1 / (2 * B))  # keep z0 finite
    z0 = stats.norm.ppf(prop)
    d = theta[:, None] - (X.sum(axis=1)[:, None] - X) / (n - 1)
    den = 6.0 * (d ** 2).sum(axis=1) ** 1.5
    a = np.divide((d ** 3).sum(axis=1), den, out=np.zeros(R), where=den > 0)
    alpha = (1 - conf) / 2
    out = []
    for z in (stats.norm.ppf(alpha), stats.norm.ppf(1 - alpha)):
        adj = stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
        out.append(row_quantile(boot, adj))
    return out[0], out[1]


def all_intervals(X, conf=0.95, B=1000, rng=None, methods=METHODS):
    """Return {method: (lo, hi)} computed on the SAME samples (paired comparison)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    rng = np.random.default_rng() if rng is None else rng
    R, n = X.shape
    res = {}
    if "t" in methods:
        res["t"] = t_interval(X, conf)
    if "percentile" in methods or "bca" in methods:
        chunk = max(1, int(_MAX_ELEMS // (B * n)))
        lo_p, hi_p, lo_b, hi_b = [], [], [], []
        for s in range(0, R, chunk):
            Xc = X[s:s + chunk]
            boot = bootstrap_means(Xc, B, rng)
            l, h = percentile_from_boot(boot, conf)
            lo_p.append(l); hi_p.append(h)
            if "bca" in methods:
                l, h = bca_from_boot(Xc, boot, conf)
                lo_b.append(l); hi_b.append(h)
        if "percentile" in methods:
            res["percentile"] = (np.concatenate(lo_p), np.concatenate(hi_p))
        if "bca" in methods:
            res["bca"] = (np.concatenate(lo_b), np.concatenate(hi_b))
    return res
