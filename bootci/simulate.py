"""Monte-Carlo coverage experiments.

Three different counts are kept strictly separate:
  reps : number of simulated datasets          (Monte-Carlo repetitions)
  B    : bootstrap resamples drawn per dataset
  n    : size of each original sample
"""
import numpy as np
import pandas as pd
from .methods import all_intervals, METHODS
from .distributions import DISTRIBUTIONS


def _rngs(seed, dist_key, n):
    keys = list(DISTRIBUTIONS)
    di = keys.index(dist_key) if dist_key in keys else 99
    ss = np.random.SeedSequence([seed, di, n])
    data_ss, boot_ss = ss.spawn(2)
    return np.random.default_rng(data_ss), np.random.default_rng(boot_ss)


def simulate_intervals(dist, n, reps, B, conf=0.95, seed=2026, dist_key=None):
    """Draw `reps` samples of size n and return (X, {method: (lo, hi)})."""
    data_rng, boot_rng = _rngs(seed, dist_key or dist.name, n)
    X = dist.sampler(data_rng, (reps, n))
    return X, all_intervals(X, conf, B, boot_rng)


def simulate_config(dist, n, reps, B, conf=0.95, seed=2026, dist_key=None):
    """Summarise one (distribution, n) cell. Returns (per-method rows, paired row)."""
    X, ci = simulate_intervals(dist, n, reps, B, conf, seed, dist_key)
    mu = dist.true_mean
    rows, cover = [], {}
    for m in METHODS:
        lo, hi = ci[m]
        c = (lo <= mu) & (mu <= hi)
        cover[m] = c
        p = c.mean()
        rows.append(dict(distribution=dist.name, n=n, method=m, conf=conf, reps=reps, B=B,
                         coverage=p, mc_se=np.sqrt(p * (1 - p) / reps),
                         miss_below=(mu < lo).mean(),   # interval sits above the truth
                         miss_above=(mu > hi).mean(),   # interval sits below the truth
                         mean_width=(hi - lo).mean(), median_width=np.median(hi - lo),
                         sd_width=(hi - lo).std(ddof=1), mean_lower=lo.mean(), mean_upper=hi.mean()))
    lt, ht = ci["t"]
    paired = dict(distribution=dist.name, n=n, reps=reps)
    for m in ("percentile", "bca"):
        lo, hi = ci[m]
        paired[f"disagree_t_vs_{m}"] = (cover["t"] != cover[m]).mean()
        paired[f"width_ratio_{m}_over_t"] = ((hi - lo) / (ht - lt)).mean()
        paired[f"mean_abs_endpoint_diff_{m}"] = (np.abs(lo - lt) + np.abs(hi - ht)).mean() / 2
    return rows, paired


def run_grid(dist_keys, ns, reps, B, conf=0.95, seed=2026, progress=None):
    """Run every (distribution, n) combination -> (summary DataFrame, paired DataFrame)."""
    rows, paired = [], []
    for dk in dist_keys:
        for n in ns:
            r, p = simulate_config(DISTRIBUTIONS[dk], n, reps, B, conf, seed, dk)
            rows += r; paired.append(p)
            if progress:
                progress(dk, n)
    return pd.DataFrame(rows), pd.DataFrame(paired)
