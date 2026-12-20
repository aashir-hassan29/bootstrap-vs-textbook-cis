"""Create every figure in figures/ from results/*.csv (and a few tiny live demos)."""
import pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from bootci import DISTRIBUTIONS, simulate_intervals
from bootci.methods import t_interval, bootstrap_means, percentile_from_boot, bca_from_boot

ROOT = pathlib.Path(__file__).parent; RES, FIG = ROOT / "results", ROOT / "figures"
COL = {"t": "#1f77b4", "percentile": "#d62728", "bca": "#2ca02c"}
LAB = {"t": "Student t", "percentile": "Percentile bootstrap", "bca": "BCa bootstrap"}
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 130})
s = pd.read_csv(RES / "summary.csv"); p = pd.read_csv(RES / "paired.csv")
dists = list(s.distribution.unique()); ns = sorted(s.n.unique())


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, bbox_inches="tight"); plt.close(fig)


def fig_distributions():
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.2)); rng = np.random.default_rng(0)
    for ax, (k, d) in zip(axs.ravel(), DISTRIBUTIONS.items()):
        x = d.sampler(rng, 200_000); lo, hi = np.percentile(x, [0.5, 99.5])
        ax.hist(x, bins=80, range=(lo, hi), density=True, color="#888"); ax.axvline(d.true_mean, color="k", ls="--", lw=1)
        ax.set_title(k, fontsize=10); ax.set_yticks([])
    save(fig, "fig1_distributions.png")


def fig_coverage():
    fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    reps = s.reps.iloc[0]; band = 1.96 * np.sqrt(.95 * .05 / reps)
    for ax, d in zip(axs.ravel(), dists):
        ax.axhspan(.95 - band, .95 + band, color="k", alpha=.10, lw=0)
        ax.axhline(.95, color="k", lw=1, ls="--")
        for m in COL:
            q = s[(s.distribution == d) & (s.method == m)]
            ax.errorbar(q.n, q.coverage, yerr=1.96 * q.mc_se, marker="o", ms=4, capsize=2, color=COL[m], label=LAB[m])
        ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.set_title(d, fontsize=10)
        ax.set_ylabel("Empirical coverage") if ax in axs[:, 0] else None
    axs[1, 1].set_xlabel("Sample size n"); axs[0, 0].legend(fontsize=8, loc="lower right")
    fig = axs.ravel()[0].figure; fig.suptitle("Coverage of nominal 95% intervals (bars = 95% Monte-Carlo error; grey band = noise around exactly 95%)", fontsize=10)
    save(fig, "fig2_coverage_by_n.png")


def fig_heat():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, m in zip(axs, ["percentile", "bca"]):
        a = s[s.method == m].pivot(index="distribution", columns="n", values="coverage").loc[dists]
        b = s[s.method == "t"].pivot(index="distribution", columns="n", values="coverage").loc[dists]
        diff = (a - b) * 100
        im = ax.imshow(diff.values, cmap="RdBu", vmin=-11, vmax=11, aspect="auto")
        ax.set_xticks(range(len(ns))); ax.set_xticklabels(ns); ax.set_yticks(range(len(dists))); ax.set_yticklabels(dists)
        ax.grid(False); ax.set_title(f"Coverage: {LAB[m]} minus t (pct. points)", fontsize=9); ax.set_xlabel("n")
        for i in range(diff.shape[0]):
            for j in range(diff.shape[1]):
                v = diff.values[i, j]; ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 6 else "black")
    fig.subplots_adjust(wspace=0.05, right=0.88)
    cax = fig.add_axes([0.9, 0.18, 0.015, 0.65]); fig.colorbar(im, cax=cax, label="blue: bootstrap better | red: t better")
    fig.savefig(FIG / "fig3_coverage_difference.png", bbox_inches="tight"); plt.close(fig)


def fig_width():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    nn = np.arange(5, 201); theory = np.sqrt((nn - 1) / nn) * stats.norm.ppf(.975) / stats.t.ppf(.975, nn - 1)
    for ax, m in zip(axs, ["percentile", "bca"]):
        for d in dists:
            q = p[p.distribution == d]; ax.plot(q.n, q[f"width_ratio_{m}_over_t"], marker="o", ms=3, label=d)
        ax.plot(nn, theory, "k--", lw=1.2, label="theory: sqrt((n-1)/n)·z/t  (Normal)")
        ax.axhline(1, color="grey", lw=.8); ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns)
        ax.set_title(f"Mean width: {LAB[m]} ÷ t", fontsize=10); ax.set_xlabel("n")
    axs[0].set_ylabel("width ratio"); axs[1].legend(fontsize=7, loc="lower right")
    save(fig, "fig4_width_ratio.png")


def fig_miss():
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, d in zip(axs, ["Normal", "Exponential", "Lognormal (extension)"]):
        q = s[(s.distribution == d) & (s.n == 30)].set_index("method").loc[list(COL)]; x = np.arange(3); w = .38
        ax.bar(x - w / 2, q.miss_below * 100, w, label="truth BELOW interval (interval too high)", color="#9ecae1")
        ax.bar(x + w / 2, q.miss_above * 100, w, label="truth ABOVE interval (interval too low)", color="#fdae6b")
        ax.axhline(2.5, color="k", ls="--", lw=1); ax.set_xticks(x); ax.set_xticklabels(["t", "percentile", "BCa"])
        ax.set_title(f"{d}, n=30", fontsize=10)
    axs[0].set_ylabel("one-sided miss rate (%)"); axs[0].legend(fontsize=7, loc="upper left")
    save(fig, "fig5_miss_asymmetry.png")


def fig_outliers():
    o = pd.read_csv(RES / "outlier_study.csv")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for m in COL:
        q = o[o.method == m]; ax.plot(q.outlier, q.mean_width, marker="o", color=COL[m], label=LAB[m])
    ax.set_xlabel("value of the single outlier (rest of sample ~ N(0,1), n=30)"); ax.set_ylabel("mean CI width")
    ax.legend(fontsize=8); save(fig, "fig6_outlier_width.png")


def fig_demo():
    x = np.array([4, 7, 5, 9, 6.0]); X = x[None]; rng = np.random.default_rng(1)
    boot = bootstrap_means(X, 10_000, rng); lp, hp = percentile_from_boot(boot); tl, th = t_interval(X)
    fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.hist(boot[0], bins=40, color="#ccc", density=True)
    for v, c, ls in [(lp[0], COL["percentile"], "-"), (hp[0], COL["percentile"], "-"), (tl[0], COL["t"], "--"), (th[0], COL["t"], "--")]:
        ax.axvline(v, color=c, ls=ls, lw=2)
    ax.axvline(x.mean(), color="k", lw=1); ax.set_xlabel("bootstrap mean"); ax.set_yticks([])
    ax.set_title(f"x=[4,7,5,9,6]: percentile [{lp[0]:.2f}, {hp[0]:.2f}] (red)  vs  t [{tl[0]:.2f}, {th[0]:.2f}] (blue dashed)", fontsize=8.5)
    save(fig, "fig7_bootstrap_demo.png")


def fig_caterpillar():
    d = DISTRIBUTIONS["Exponential"]; X, ci = simulate_intervals(d, 20, 60, 1000, seed=5, dist_key="Exponential")
    fig, axs = plt.subplots(1, 3, figsize=(11, 5), sharey=True)
    for ax, m in zip(axs, COL):
        lo, hi = ci[m]; miss = (lo > d.true_mean) | (hi < d.true_mean)
        for i in range(60):
            ax.plot([lo[i], hi[i]], [i, i], color="#d62728" if miss[i] else "#888", lw=1.4)
        ax.axvline(d.true_mean, color="k", ls="--"); ax.set_title(f"{LAB[m]}: {miss.sum()}/60 miss", fontsize=10); ax.set_xlabel("interval")
    axs[0].set_ylabel("simulated sample #"); fig.suptitle("60 intervals from Exponential(1) samples, n=20 (red = misses the true mean 1.0)", fontsize=10)
    save(fig, "fig8_intervals_exponential.png")


def fig_real():
    r = pd.read_csv(RES / "realdata_summary.csv"); names = list(r.distribution.unique())
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True); reps = r.reps.iloc[0]; band = 1.96 * np.sqrt(.95 * .05 / reps)
    for ax, d in zip(axs, names):
        ax.axhspan(.95 - band, .95 + band, color="k", alpha=.10, lw=0); ax.axhline(.95, color="k", ls="--", lw=1)
        for m in COL:
            q = r[(r.distribution == d) & (r.method == m)]; ax.errorbar(q.n, q.coverage, yerr=1.96 * q.mc_se, marker="o", ms=4, capsize=2, color=COL[m], label=LAB[m])
        ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.set_title(d, fontsize=9); ax.set_xlabel("n")
    axs[0].set_ylabel("coverage"); axs[0].legend(fontsize=8); save(fig, "fig9_realdata_coverage.png")


for f in (fig_distributions, fig_coverage, fig_heat, fig_width, fig_miss, fig_outliers, fig_demo, fig_caterpillar, fig_real):
    f(); print("made", f.__name__)
