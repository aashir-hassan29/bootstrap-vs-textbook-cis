"""Validation tests. Run:  python tests/test_methods.py   (or: pytest -q)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy import stats
from bootci.methods import (t_interval, bootstrap_means, row_quantile,
                            percentile_from_boot, bca_from_boot)
from bootci.distributions import DISTRIBUTIONS
from bootci.simulate import simulate_config


def test_t_matches_scipy():
    x = np.random.default_rng(1).normal(5, 2, 17)
    lo, hi = t_interval(x, 0.95)
    ref = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    assert np.allclose([lo[0], hi[0]], ref)


def test_worked_example_by_hand():
    # hand calculation: mean 6.2, s^2 = 14.8/4 = 3.7, SE = sqrt(3.7/5), t_{.975,4} = 2.7764
    x = np.array([4, 7, 5, 9, 6.0])
    lo, hi = t_interval(x, 0.95)
    assert abs(x.mean() - 6.2) < 1e-12 and abs(x.var(ddof=1) - 3.7) < 1e-12
    assert abs(lo[0] - (6.2 - 2.7764451 * np.sqrt(3.7 / 5))) < 1e-5


def test_row_quantile_equals_numpy():
    rng = np.random.default_rng(2)
    b = rng.normal(size=(4, 999))
    for p in (0.025, 0.5, 0.975):
        assert np.allclose(row_quantile(b, p), np.quantile(b, p, axis=1))


def test_bootstrap_se_is_plugin_se():
    # theory: Var*(xbar*) = (1/n) * (1/n) sum (x - xbar)^2 = ((n-1)/n) * s^2/n
    x = np.random.default_rng(3).exponential(size=(1, 25))
    boot = bootstrap_means(x, 200_000, np.random.default_rng(4))
    theory = np.sqrt(np.mean((x[0] - x[0].mean()) ** 2) / 25)
    assert abs(boot.std() / theory - 1) < 0.01


def test_percentile_and_bca_vs_scipy():
    x = np.random.default_rng(5).lognormal(size=30)
    X = x[None, :]
    boot = bootstrap_means(X, 100_000, np.random.default_rng(6))
    lp, hp = percentile_from_boot(boot, 0.95)
    lb, hb = bca_from_boot(X, boot, 0.95)
    for method, (l, h) in (("percentile", (lp[0], hp[0])), ("BCa", (lb[0], hb[0]))):
        ref = stats.bootstrap((x,), np.mean, confidence_level=0.95, n_resamples=100_000,
                              method=method, random_state=7).confidence_interval
        width = ref.high - ref.low
        assert abs(l - ref.low) < 0.02 * width and abs(h - ref.high) < 0.02 * width, (method, l, h, ref)


def test_reproducible():
    d = DISTRIBUTIONS["Exponential"]
    a = simulate_config(d, 10, 200, 100, seed=1, dist_key="Exponential")[0]
    b = simulate_config(d, 10, 200, 100, seed=1, dist_key="Exponential")[0]
    assert a == b


def test_t_exact_on_normal():
    # coverage of the t interval on normal data must be 95% within 3 Monte-Carlo SE
    rows, _ = simulate_config(DISTRIBUTIONS["Normal"], 10, 20_000, 50, seed=11, dist_key="Normal")
    t = [r for r in rows if r["method"] == "t"][0]
    assert abs(t["coverage"] - 0.95) < 3 * t["mc_se"], t


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
