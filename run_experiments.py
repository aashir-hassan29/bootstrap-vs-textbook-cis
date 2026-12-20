"""Reproduce every number in results/.   Usage examples:
    python run_experiments.py main --dists Normal Exponential      # partial run
    python run_experiments.py main --merge                          # combine partial runs
    python run_experiments.py outliers
    python run_experiments.py realdata
"""
import argparse, pathlib, time
import numpy as np, pandas as pd
from bootci import DISTRIBUTIONS, run_grid, all_intervals, empirical_dist, simulate_config

ROOT = pathlib.Path(__file__).parent
RES, PARTS = ROOT / "results", ROOT / "results" / "parts"
NS = [10, 20, 30, 50, 100, 200]
SEED, REPS, B, CONF = 2026, 5000, 2000, 0.95


def main_grid(a):
    PARTS.mkdir(parents=True, exist_ok=True)
    if a.merge:
        s = pd.concat([pd.read_csv(f) for f in sorted(PARTS.glob("summary_*.csv"))])
        p = pd.concat([pd.read_csv(f) for f in sorted(PARTS.glob("paired_*.csv"))])
        order = {k: i for i, k in enumerate(DISTRIBUTIONS)}
        for df, name in ((s, "summary"), (p, "paired")):
            df["o"] = df["distribution"].map(lambda d: order[next(k for k in order if DISTRIBUTIONS[k].name == d)])
            df.sort_values(["o", "n"], kind="stable").drop(columns="o").to_csv(RES / f"{name}.csv", index=False)
        print("merged", len(s), "summary rows"); return
    for dk in (a.dists or list(DISTRIBUTIONS)):
        t = time.time()
        s, p = run_grid([dk], NS, a.reps, a.B, CONF, SEED)
        tag = dk.split()[0].lower()
        s.to_csv(PARTS / f"summary_{tag}.csv", index=False); p.to_csv(PARTS / f"paired_{tag}.csv", index=False)
        print(f"{dk}: {time.time()-t:.0f}s")


def outliers(a):
    """One observation of a N(0,1) sample (n=30) is replaced by an outlier of size m."""
    rows = []
    for m in [0, 3, 5, 10, 20, 50]:
        rng = np.random.default_rng([SEED, 7, m])
        X = rng.normal(size=(2000, 30)); X[:, 0] = m          # fixed outlier value in every sample
        ci = all_intervals(X, CONF, 1000, np.random.default_rng([SEED, 8, m]))
        for meth, (lo, hi) in ci.items():
            rows.append(dict(outlier=m, method=meth, mean_width=(hi - lo).mean(),
                             mean_lower=lo.mean(), mean_upper=hi.mean()))
    pd.DataFrame(rows).to_csv(RES / "outlier_study.csv", index=False)
    print(pd.DataFrame(rows).pivot(index="outlier", columns="method", values="mean_width").round(3))


def realdata(a):
    df = pd.read_csv(ROOT / "data" / "insurance.csv")
    pops = {"charges (all, N=1338)": df["charges"], "charges (smokers, N=274)": df.loc[df.smoker == "yes", "charges"],
            "bmi (all, N=1338)": df["bmi"]}
    S, P = [], []
    for name, v in pops.items():
        d = empirical_dist(v, name)
        for n in NS:
            r, p = simulate_config(d, n, a.reps, a.B, CONF, SEED, dist_key=name); S += r; P.append(p)
    pd.DataFrame(S).to_csv(RES / "realdata_summary.csv", index=False)
    pd.DataFrame(P).to_csv(RES / "realdata_paired.csv", index=False)
    print(pd.DataFrame(S).pivot_table(index=["distribution", "n"], columns="method", values="coverage").round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["main", "outliers", "realdata"])
    ap.add_argument("--dists", nargs="*"); ap.add_argument("--merge", action="store_true")
    ap.add_argument("--reps", type=int, default=REPS); ap.add_argument("--B", type=int, default=B)
    a = ap.parse_args()
    {"main": main_grid, "outliers": outliers, "realdata": realdata}[a.exp](a)
