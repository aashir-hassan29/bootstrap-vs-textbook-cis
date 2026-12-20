"""Streamlit app:  Bootstrap vs Textbook Formulas - when do confidence intervals disagree?
Run with:  streamlit run app.py
"""
import pathlib
import numpy as np, pandas as pd, streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from bootci import DISTRIBUTIONS, empirical_dist, simulate_config, simulate_intervals
from bootci.methods import t_interval, bootstrap_means, percentile_from_boot, bca_from_boot, all_intervals

ROOT = pathlib.Path(__file__).parent
COL = {"t": "#1f77b4", "percentile": "#d62728", "bca": "#2ca02c"}
LAB = {"t": "Student t", "percentile": "Percentile bootstrap", "bca": "BCa bootstrap"}
ELEMS_PER_SEC = 8e7      # conservative speed estimate (measured ~1.1e8 on the dev machine)
MAX_ELEMS = 3e9          # refuse jobs bigger than this (~40 s+)

st.set_page_config(page_title="Bootstrap vs Textbook CIs", layout="wide")
plt.rcParams.update({"axes.grid": True, "grid.alpha": .3})


def show(fig):
    st.pyplot(fig); plt.close(fig)


@st.cache_data
def load(name):
    f = ROOT / "results" / name
    return pd.read_csv(f) if f.exists() else None


# ---------------------------------------------------------------- page 1
def page_theory():
    st.title("Bootstrap vs textbook confidence intervals")
    st.write("A simulation study of **when the two disagree** — and why. Use the sidebar to move between pages.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("A. Textbook Student-t interval")
        st.latex(r"\bar x \;\pm\; t_{1-\alpha/2,\;n-1}\cdot \frac{s}{\sqrt n}")
        st.markdown("""
- **x̄** sample mean, **s** sample standard deviation (divisor n−1), **n** sample size
- **df = n−1** degrees of freedom; **t-critical** value widens the interval because s is only an estimate
- **s/√n** is the standard error of the mean; **confidence level** = 1−α
- *Assumes* the sampling distribution of (x̄−μ)/(s/√n) is a t distribution — exact for normal data, approximate otherwise (CLT).""")
    with c2:
        st.subheader("B. Percentile bootstrap interval")
        st.markdown("""
1. Resample **n** values *with replacement* from the observed sample
2. Compute the mean of that resample
3. Repeat **B** times → bootstrap distribution of the mean
4. Take the α/2 and 1−α/2 quantiles""")
        st.latex(r"\big[\,\hat q_{\alpha/2},\;\hat q_{1-\alpha/2}\,\big]")
        st.markdown("**BCa** (extension) shifts those quantile levels using a bias term z₀ and an acceleration term a:")
        st.latex(r"\alpha_{1,2}=\Phi\!\Big(z_0+\frac{z_0+z_{\alpha}}{1-a(z_0+z_{\alpha})}\Big)")
    st.subheader("Why they can disagree")
    st.markdown(r"""
- **Bootstrap SE is slightly too small.** The bootstrap treats the sample as the population, so its variance is the *plug-in* variance
  $\frac1n\sum(x_i-\bar x)^2=\frac{n-1}{n}s^2$. The percentile interval is therefore narrower by about $\sqrt{(n-1)/n}$ **and** it uses a normal-like
  quantile (≈1.96) instead of $t_{n-1}$ (e.g. 2.26 at n=10). Both effects shrink as n grows → **under-coverage for small n**.
- **Skewness.** For skewed data the sampling distribution of x̄ is skewed. The t interval is symmetric and ignores this (errors are lopsided);
  BCa tries to correct for it.
- **Heavy tails / outliers.** A few extreme values inflate s (hurting the t width) and make bootstrap quantiles unstable.

**Three different counts are used throughout — don't mix them up:**
`n` = size of each original sample · `B` = bootstrap resamples per sample · `reps` = number of simulated samples (Monte-Carlo repetitions).
""")


# ---------------------------------------------------------------- page 2
def page_bootstrap():
    st.title("Bootstrap, step by step")
    txt = st.text_input("Your sample (comma-separated numbers)", "4, 7, 5, 9, 6")
    try:
        x = np.array([float(v) for v in txt.replace(";", ",").split(",") if v.strip()])
        assert len(x) >= 2
    except Exception:
        st.error("Enter at least two numbers separated by commas."); return
    n = len(x)
    c1, c2, c3 = st.columns(3)
    B = c1.slider("Bootstrap resamples B", 100, 20000, 5000, 100)
    conf = c2.slider("Confidence level", 0.80, 0.99, 0.95, 0.01)
    seed = int(c3.number_input("Random seed", 0, 10**6, 1))
    rng = np.random.default_rng(seed)
    X = x[None, :]
    boot = bootstrap_means(X, B, rng)
    st.markdown(f"**Original sample** (n = {n}): `{x.tolist()}` → mean x̄ = **{x.mean():.3f}**, s = **{x.std(ddof=1):.3f}**")
    k = st.slider("Show the first k resamples", 1, 10, 5)
    rs = np.random.default_rng(seed + 1).integers(0, n, size=(k, n))
    st.dataframe(pd.DataFrame({"resample #": range(1, k + 1), "values drawn (with replacement)": [x[r].tolist() for r in rs],
                               "mean": x[rs].mean(axis=1).round(3)}), hide_index=True)
    st.caption("Notice values can repeat and others can be missing — that is what 'with replacement' means. Repeating this B times gives the bootstrap distribution below.")
    tl, th = t_interval(X, conf); pl, ph = percentile_from_boot(boot, conf); bl, bh = bca_from_boot(X, boot, conf)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(boot[0], bins=50, color="#ccc", density=True)
    for v, m, ls in [(pl[0], "percentile", "-"), (ph[0], "percentile", "-"), (tl[0], "t", "--"), (th[0], "t", "--")]:
        ax.axvline(v, color=COL[m], ls=ls, lw=2)
    ax.axvline(x.mean(), color="k", lw=1); ax.set_yticks([]); ax.set_xlabel("bootstrap mean")
    ax.set_title("Bootstrap distribution of the mean. Red = percentile CI, blue dashed = t CI"); show(fig)
    st.dataframe(pd.DataFrame({"method": [LAB["t"], LAB["percentile"], LAB["bca"]],
                               "lower": [tl[0], pl[0], bl[0]], "upper": [th[0], ph[0], bh[0]],
                               "width": [th[0] - tl[0], ph[0] - pl[0], bh[0] - bl[0]]}).round(3), hide_index=True)
    plug = np.sqrt(np.mean((x - x.mean()) ** 2) / n)
    c1, c2, c3 = st.columns(3)
    c1.metric("Textbook SE  s/√n", f"{x.std(ddof=1) / np.sqrt(n):.4f}")
    c2.metric("Bootstrap SE (simulated)", f"{boot.std(ddof=1):.4f}")
    c3.metric("Theory: plug-in SE", f"{plug:.4f}", help="sqrt(mean((x-xbar)^2)/n) = sqrt((n-1)/n) * s/sqrt(n)")


# ---------------------------------------------------------------- page 3
def page_lab():
    st.title("Simulation lab")
    st.write("Generate many samples from a known distribution, build every interval, and count how often it captures the true mean.")
    c1, c2 = st.columns(2)
    dk = c1.selectbox("Data-generating distribution", list(DISTRIBUTIONS))
    ns = c2.multiselect("Sample sizes n", [10, 20, 30, 50, 100, 200], [10, 30, 100])
    c1, c2, c3, c4 = st.columns(4)
    reps = int(c1.number_input("Simulation repetitions (reps)", 100, 20000, 1000, 100))
    B = int(c2.number_input("Bootstrap resamples per sample (B)", 100, 5000, 500, 100))
    conf = c3.slider("Confidence level", 0.80, 0.99, 0.95, 0.01)
    seed = int(c4.number_input("Seed", 0, 10**6, 2026))
    d = DISTRIBUTIONS[dk]; st.caption(f"{d.note}  True mean = {d.true_mean:.4f}")
    cost = reps * B * sum(ns)
    st.write(f"Estimated work: **~{cost / ELEMS_PER_SEC:.0f} s**")
    if cost > MAX_ELEMS:
        st.error("Too much computation for the live app — lower reps, B or the sample sizes (the saved results page has full-scale runs)."); return
    if st.button("Run simulation", type="primary") and ns:
        rows, bar = [], st.progress(0.0)
        for i, n in enumerate(sorted(ns)):
            r, _ = simulate_config(d, n, reps, B, conf, seed, dk); rows += r; bar.progress((i + 1) / len(ns))
        st.session_state["lab"] = (pd.DataFrame(rows), dk, conf, reps, seed)
    if "lab" in st.session_state:
        df, dk0, conf0, reps0, seed0 = st.session_state["lab"]
        st.subheader(f"Results — {dk0}, nominal {conf0:.0%}, reps = {reps0}")
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
        for m in COL:
            q = df[df.method == m]
            axs[0].errorbar(q.n, q.coverage, yerr=1.96 * q.mc_se, marker="o", capsize=3, color=COL[m], label=LAB[m])
            axs[1].plot(q.n, q.mean_width, marker="o", color=COL[m], label=LAB[m])
        axs[0].axhline(conf0, color="k", ls="--"); axs[0].set_title("Empirical coverage (±95% MC error)"); axs[1].set_title("Mean interval width")
        for a in axs: a.set_xscale("log"); a.set_xticks(sorted(df.n.unique())); a.set_xticklabels(sorted(df.n.unique())); a.set_xlabel("n")
        axs[0].legend(); show(fig)
        out = df[["n", "method", "coverage", "mc_se", "miss_below", "miss_above", "mean_width", "mean_lower", "mean_upper"]].copy()
        st.dataframe(out.round(4), hide_index=True)
        st.caption("miss_below = true mean lies below the interval; miss_above = true mean lies above it. For a perfect 95% interval both are 2.5%.")
        n_show = st.selectbox("Show individual intervals for n =", sorted(df.n.unique()))
        _, ci = simulate_intervals(DISTRIBUTIONS[dk0], n_show, 50, min(B, 1000), conf0, seed0 + 1, dk0)
        fig, axs = plt.subplots(1, 3, figsize=(11, 4.5), sharey=True); mu = DISTRIBUTIONS[dk0].true_mean
        for ax, m in zip(axs, COL):
            lo, hi = ci[m]; miss = (lo > mu) | (hi < mu)
            for i in range(50): ax.plot([lo[i], hi[i]], [i, i], color="#d62728" if miss[i] else "#888", lw=1.3)
            ax.axvline(mu, color="k", ls="--"); ax.set_title(f"{LAB[m]}: {miss.sum()}/50 miss", fontsize=10)
        show(fig)


# ---------------------------------------------------------------- page 4
def page_results():
    st.title("Full-scale saved results")
    s, p = load("summary.csv"), load("paired.csv")
    if s is None:
        st.error("results/summary.csv not found — run `python run_experiments.py main` first."); return
    st.caption(f"{int(s.reps.iloc[0])} simulated samples per cell, B = {int(s.B.iloc[0])} bootstrap resamples, nominal {s.conf.iloc[0]:.0%}, seed 2026.")
    dsel = st.multiselect("Distributions", list(s.distribution.unique()), list(s.distribution.unique())[:3])
    metric = st.radio("Metric", ["coverage", "mean_width", "miss_below", "miss_above", "mean_lower", "mean_upper"], horizontal=True)
    if dsel:
        fig, axs = plt.subplots(1, len(dsel), figsize=(4.2 * len(dsel), 3.4), squeeze=False)
        for ax, d in zip(axs[0], dsel):
            for m in COL:
                q = s[(s.distribution == d) & (s.method == m)]
                ax.plot(q.n, q[metric], marker="o", color=COL[m], label=LAB[m])
            if metric == "coverage": ax.axhline(s.conf.iloc[0], color="k", ls="--")
            ax.set_xscale("log"); ax.set_xticks(sorted(s.n.unique())); ax.set_xticklabels(sorted(s.n.unique())); ax.set_title(d, fontsize=10); ax.set_xlabel("n")
        axs[0][0].legend(fontsize=8); show(fig)
        st.dataframe(s[s.distribution.isin(dsel)].pivot_table(index=["distribution", "n"], columns="method", values=metric, sort=False).round(4))
    st.subheader("Where do they disagree?")
    st.write("`disagree` = share of samples where one interval captured the true mean and the other did not (same samples, paired).")
    if p is not None:
        st.dataframe(p[p.distribution.isin(dsel)].round(4), hide_index=True)
    with st.expander("Static report figures"):
        for f in sorted((ROOT / "figures").glob("fig*.png")):
            st.image(str(f), caption=f.name)


# ---------------------------------------------------------------- page 5
def page_outliers():
    st.title("Outlier lab")
    st.write("Take a clean N(0,1) sample, replace some observations with an outlier, and watch each interval react.")
    c1, c2, c3, c4 = st.columns(4)
    n = c1.slider("n", 10, 200, 30, 5); val = c2.slider("Outlier value", 0.0, 100.0, 10.0, 1.0)
    k = c3.slider("Number of outliers", 0, 5, 1); seed = int(c4.number_input("Seed", 0, 10**6, 3))
    x = np.random.default_rng(seed).normal(size=n); x[:k] = val
    def cis(v):
        return all_intervals(v[None, :], 0.95, 2000, np.random.default_rng(seed + 100))
    ci = cis(x)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for i, m in enumerate(COL):
        ax.plot([ci[m][0][0], ci[m][1][0]], [i, i], lw=6, color=COL[m], solid_capstyle="butt"); ax.text(ci[m][1][0], i + .18, LAB[m], fontsize=8)
    ax.axvline(0, color="k", ls="--"); ax.axvline(x.mean(), color="grey"); ax.set_yticks([]); ax.set_xlabel("interval (dashed = true mean 0, grey = sample mean)"); show(fig)
    st.dataframe(pd.DataFrame({"method": [LAB[m] for m in COL], "lower": [ci[m][0][0] for m in COL], "upper": [ci[m][1][0] for m in COL],
                               "width": [ci[m][1][0] - ci[m][0][0] for m in COL]}).round(3), hide_index=True)
    st.subheader("Width as the outlier grows (same sample)")
    grid = np.linspace(0, 50, 11); W = {m: [] for m in COL}
    for g in grid:
        y = x.copy(); y[:max(k, 1)] = g; c = cis(y)
        for m in COL: W[m].append(c[m][1][0] - c[m][0][0])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for m in COL: ax.plot(grid, W[m], marker="o", color=COL[m], label=LAB[m])
    ax.set_xlabel("outlier value"); ax.set_ylabel("CI width"); ax.legend(fontsize=8); show(fig)
    st.caption("Takeaway from the full study (results page): with 10% contamination the t interval stays near 95% coverage (it is *conservative*), while bootstrap intervals under-cover at small n.")


# ---------------------------------------------------------------- page 6
def page_real():
    st.title("Real data: medical insurance charges")
    f = ROOT / "data" / "insurance.csv"
    if not f.exists():
        st.error("data/insurance.csv not found."); return
    df = pd.read_csv(f)
    c1, c2 = st.columns(2)
    col = c1.selectbox("Variable", ["charges", "bmi", "age"]); grp = c2.selectbox("Group", ["all", "smokers", "non-smokers"])
    v = df[col] if grp == "all" else df.loc[df.smoker == ("yes" if grp == "smokers" else "no"), col]
    v = v.to_numpy(float); N = len(v)
    st.write(f"N = **{N}**, mean = **{v.mean():,.2f}**, SD = {v.std(ddof=1):,.2f}, skewness = **{stats.skew(v):.2f}**")
    fig, ax = plt.subplots(figsize=(7, 2.8)); ax.hist(v, bins=40, color="#999"); ax.axvline(v.mean(), color="k", ls="--"); show(fig)
    st.markdown("**We treat these N values as the population** (its mean is exactly known) and repeatedly draw samples of size n from it with replacement.")
    n = st.select_slider("Sample size n", [10, 20, 30, 50, 100, 200], 30)
    seed = int(st.number_input("Seed", 0, 10**6, 11, key="rs"))
    pop = empirical_dist(v, f"{col} ({grp})")
    x = pop.sampler(np.random.default_rng(seed), (1, n)); ci = all_intervals(x, 0.95, 2000, np.random.default_rng(seed))
    st.write(f"One sample of n = {n}: mean = {x.mean():,.2f}. True population mean = {pop.true_mean:,.2f}")
    st.dataframe(pd.DataFrame({"method": [LAB[m] for m in COL], "lower": [ci[m][0][0] for m in COL], "upper": [ci[m][1][0] for m in COL],
                               "captures true mean?": [bool(ci[m][0][0] <= pop.true_mean <= ci[m][1][0]) for m in COL]}).round(2), hide_index=True)
    r = load("realdata_summary.csv")
    if r is not None:
        st.subheader("Saved coverage experiment on these data (5,000 samples per cell)")
        st.dataframe(r.pivot_table(index=["distribution", "n"], columns="method", values="coverage", sort=False).round(3))
    if st.button("Run a live coverage experiment for this variable/group at the chosen n"):
        reps, B = 1000, 500
        rows, _ = simulate_config(pop, n, reps, B, 0.95, seed, dist_key=pop.name)
        st.dataframe(pd.DataFrame(rows)[["method", "coverage", "mc_se", "mean_width"]].round(4), hide_index=True)


# ---------------------------------------------------------------- page 7
def page_claim():
    st.title("AI vs You: testing an AI-generated claim")
    st.markdown("""
**Claim under test** (a typical AI answer): *“Bootstrap confidence intervals have better coverage than t-intervals for small, skewed samples.”*

**How we test it.** Coverage is only meaningful when the truth is known, so we draw samples from Exponential(1) and Lognormal(0,1) — both right-skewed, true means known —
at n = 10, 20, 30, build all intervals on the same samples, and ask which method's coverage is **closer to 95%**.
""")
    s = load("summary.csv")
    if s is None:
        st.error("Run the main experiment first."); return
    sk = s[s.distribution.isin(["Exponential", "Lognormal (extension)"]) & (s.n <= 30)].copy()
    sk["error"] = (sk.coverage - sk.conf).abs() * 100
    piv = sk.pivot_table(index=["distribution", "n"], columns="method", values="error", sort=False)
    st.write("Absolute distance from nominal coverage, in percentage points (smaller = better):")
    st.dataframe(piv[["t", "percentile", "bca"]].round(2))
    cells = len(piv)
    wp, wb = int((piv.percentile < piv.t).sum()), int((piv.bca < piv.t).sum())
    c1, c2 = st.columns(2)
    c1.metric("Percentile bootstrap closer than t", f"{wp} of {cells} cells")
    c2.metric("BCa bootstrap closer than t", f"{wb} of {cells} cells")
    st.markdown("""
**Verdict (read together with the figures):** the claim, as stated, is **not supported** for the percentile bootstrap, which is at least as bad as t in every cell.
BCa is at best marginally better in the most extreme skew, within a fraction of a point (compare with the Monte-Carlo error bars on the results page) — and it is worse for heavy tails.
The defensible version of the claim is narrower: *for skewed data, BCa balances the two tail-miss rates better than t* (see miss_below / miss_above on the results page).
""")
    st.subheader("Your own AI claim → log entry")
    claim = st.text_area("Paste the AI's claim", "")
    st.code(f"AI TOOL: ____\nPROMPT: ____\nAI CLAIM: {claim or '____'}\nMY TEST: simulation, reps=5000, B=2000, seed=2026\nVERDICT: ____\nEVIDENCE: results/summary.csv", language="text")


PAGES = {"1 · Theory": page_theory, "2 · Bootstrap step by step": page_bootstrap, "3 · Simulation lab": page_lab,
         "4 · Saved full-scale results": page_results, "5 · Outlier lab": page_outliers,
         "6 · Real data (insurance)": page_real, "7 · AI vs You": page_claim}
choice = st.sidebar.radio("Page", list(PAGES))
st.sidebar.caption("Course: Probability & Statistics · Project 8")
PAGES[choice]()
