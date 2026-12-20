# Bootstrap vs Textbook Formulas — when do confidence intervals disagree?

Probability & Statistics end-semester project (Project 8) · Streamlit app + simulation study.

![coverage](figures/fig2_coverage_by_n.png)

## What this project does
Compares three 95% confidence intervals for a population **mean**, on the *same* simulated samples:

| method | formula / idea |
|---|---|
| Student **t** (textbook) | x̄ ± t(1−α/2, n−1)·s/√n |
| **Percentile bootstrap** (primary) | α/2 and 1−α/2 quantiles of B resampled means |
| **BCa bootstrap** (extension) | percentile bootstrap with bias (z₀) and acceleration (a) corrections |

Data come from six known distributions (Normal, Exponential, Uniform, Student-t df=3, Contaminated normal, plus Lognormal as an extra stress test) at n = 10, 20, 30, 50, 100, 200.
Because the true mean is known, we can measure **coverage** (how often the interval contains it), **width**, one-sided miss rates, and how often the methods **disagree**.
A real-data extension treats `data/insurance.csv` (1,338 insurance charges, a public dataset) as a population and repeats the experiment.

Three counts are kept apart everywhere: **n** (size of each sample) · **B** (bootstrap resamples per sample) · **reps** (simulated samples).
Saved results: reps = 5,000, B = 2,000, seed = 2026, 95% level (Monte-Carlo SE of a coverage near 95% ≈ 0.3 percentage points).

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py                       # the interactive app
python tests/test_methods.py               # 7 validation tests (vs scipy and hand calculation)
python tests/smoke_test_app.py             # runs every app page against a stand-in streamlit
# reproduce all saved results (~8 minutes total):
python run_experiments.py main --dists Normal Exponential Uniform
python run_experiments.py main --dists "Student t (df=3)" "Contaminated normal" "Lognormal (extension)"
python run_experiments.py main --merge
python run_experiments.py outliers
python run_experiments.py realdata
python make_figures.py
```

## Key findings (all read directly from `results/*.csv`)
1. **t is exact on normal data** (coverage 94.8–95.1% at every n). Both bootstraps under-cover at small n: 90.5% / 90.6% at n=10, because the bootstrap SE is √((n−1)/n)·s/√n and it ignores the t-quantile. Width ratio percentile/t at n=10 is 0.816 (theory 0.822).
2. **Skewed data (Exponential):** every method under-covers for small n (n=10: t 90.9, percentile 87.4, BCa 88.7); all three converge to ≈94.5–94.8% at n=200.
3. **Heavy tails / contamination:** t stays *conservative* (96.5% at n=10 for contaminated normal), while percentile (89.5%) and especially BCa (85.6%) under-cover badly.
4. **Extreme skew (Lognormal):** nobody reaches 95% even at n=200 (all ≈92.6%). BCa is slightly ahead at n=30–100 (+0.6 to +1.3 points).
5. **What bootstrap-BCa really fixes is balance, not total coverage:** Exponential, n=30 — t misses the truth on the high side 6.7% vs low side 0.8%; BCa 4.7% vs 3.0%.
6. **Real data (insurance charges, skew 1.51):** at n=30 coverage t 93.5%, percentile 93.0%, BCa 94.2%; at n=10 BCa is *worse* than t (86.3% vs 88.5%).
7. **Outliers (n=30, one outlier of size 50):** mean width t 6.86, percentile 5.48, BCa 8.53.

**AI-vs-You claim tested:** "bootstrap CIs have better coverage than t for small skewed samples" → *not supported* for percentile bootstrap (closer to 95% than t in 0 of 6 skewed cells with n ≤ 30); BCa wins 2 of 6, by ≤0.5 points (≈ within noise). See page 7 of the app.

## Validation
- t interval = `scipy.stats.t.interval`; hand-worked example x=[4,7,5,9,6] (mean 6.2, s²=3.7, t=2.7764).
- Own percentile and BCa code agree with `scipy.stats.bootstrap` (within 2% of the width, B=100,000).
- Bootstrap SE matches the plug-in theory √(Σ(x−x̄)²/n²) within 1%.
- Saved results re-created bit-for-bit from the seed (checked on the Exponential n=30 cell).

## Limitations
Only the mean is studied; contamination is symmetric; only 95% is in the saved grid (the app can change it); bootstrap-t and other variants are not included; why BCa degrades under heavy tails (noisy jackknife acceleration?) is a *hypothesis*, not tested here.

## Files
`bootci/` engine · `app.py` Streamlit app · `run_experiments.py` · `make_figures.py` · `tests/` · `data/insurance.csv` · `results/` · `figures/` · `docs/half_page_plan.md`

## TODO before submission
Add app screenshots to this README · record the 3-min demo · write the 5–8 page report and the 1–2 page AI-use log · (optional) LinkedIn post.
