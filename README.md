# Bootstrap vs Textbook Confidence Intervals

### When Do Bootstrap and Student-t Confidence Intervals Disagree?

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red?logo=streamlit)
![Statistics](https://img.shields.io/badge/Field-Statistics-purple)
![Status](https://img.shields.io/badge/Project-Completed-success)

A Probability and Statistics research project comparing traditional Student-t confidence intervals with bootstrap-based methods through Monte Carlo simulations and real-world data analysis.

---

## Overview

Confidence intervals are widely used in statistics to estimate unknown population parameters. The traditional Student-t method is commonly used to estimate the population mean, but bootstrap methods provide an alternative approach that relies on repeated resampling.

This project investigates:

**When do bootstrap confidence intervals and traditional Student-t confidence intervals produce different results, and how do their performances change under different data distributions and sample sizes?**

The project combines statistical theory, computational experiments, interactive visualization, and real-world dataset analysis.

## Research Objectives

- Understand the mathematical foundation of Student-t and bootstrap confidence intervals.
- Compare three confidence interval estimation methods.
- Investigate the effect of sample size and data distribution.
- Evaluate confidence interval coverage and width.
- Study the effects of skewness, heavy tails, and outliers.
- Validate simulation results using statistical libraries.
- Present findings through an interactive Streamlit application.

## Methods Compared

### 1. Student-t Confidence Interval

The traditional textbook method:

\[
\bar{x} \pm t_{1-\alpha/2,n-1}\frac{s}{\sqrt{n}}
\]

It uses the sample mean, sample standard deviation, and Student-t critical value.

### 2. Percentile Bootstrap

This method repeatedly resamples observations with replacement and calculates the mean of each resample.

The confidence interval is obtained from the lower and upper percentiles of the bootstrap distribution.

### 3. Bias-Corrected and Accelerated (BCa) Bootstrap

BCa is an extension of the percentile bootstrap that adjusts the percentile levels using bias correction and acceleration.

It attempts to account for bias and skewness in the bootstrap distribution.

---

## Experimental Design

The simulation study uses six probability distributions:

| Distribution | Purpose |
|---|---|
| Normal | Baseline comparison |
| Exponential | Positive skewness |
| Uniform | Bounded distribution |
| Student-t (df=3) | Heavy-tailed data |
| Contaminated Normal | Effect of extreme observations |
| Lognormal | Extreme skewness |

### Simulation Parameters

| Parameter | Value |
|---|---:|
| Confidence level | 95% |
| Simulation repetitions | 5,000 |
| Bootstrap resamples (B) | 2,000 |
| Random seed | 2026 |
| Sample sizes (n) | 10, 20, 30, 50, 100, 200 |

Three counts are distinguished throughout the project:

- **n:** Number of observations in each original sample.
- **B:** Number of bootstrap resamples.
- **reps:** Number of Monte Carlo simulation repetitions.

## Key Findings

The experiments produced several important findings.

### 1. Normal Distribution

The Student-t method achieved approximately 94.8%–95.1% coverage across the tested sample sizes.

The bootstrap methods showed under-coverage at small sample sizes.

### 2. Skewed Data

For the Exponential distribution at n = 10:

| Method | Coverage |
|---|---:|
| Student-t | 90.9% |
| Percentile Bootstrap | 87.4% |
| BCa Bootstrap | 88.7% |

All three methods improved as the sample size increased.

### 3. Heavy Tails and Contamination

For contaminated normal data at n = 10:

- Student-t coverage: 96.5%
- Percentile Bootstrap coverage: 89.5%
- BCa Bootstrap coverage: 85.6%

The bootstrap methods experienced considerable under-coverage in this experiment.

### 4. Lognormal Distribution

Even at n = 200, none of the methods reached the nominal 95% coverage level. All achieved approximately 92.6%.

### 5. Real-World Data Analysis

The project also uses an insurance charges dataset containing 1,338 observations.

For n = 30:

| Method | Coverage |
|---|---:|
| Student-t | 93.5% |
| Percentile Bootstrap | 93.0% |
| BCa Bootstrap | 94.2% |

These findings demonstrate that the performance of confidence interval methods depends on the underlying data distribution and sample size.

---

## Visualizations

The project includes nine figures generated from the simulation and analysis results.

### Coverage Comparison

![Coverage by Sample Size](figures/fig2_coverage_by_n.png)

### Coverage Difference

![Coverage Difference](figures/fig3_coverage_difference.png)

### Confidence Interval Width

![Width Ratio](figures/fig4_width_ratio.png)

### Outlier Analysis

![Outlier Width](figures/fig6_outlier_width.png)

Additional visualizations are available in the `figures/` directory.

---

## Interactive Streamlit Application

The project includes an interactive application that allows users to explore confidence interval methods and perform their own experiments.

### Application Features

- Statistical theory and formula explanations.
- Step-by-step bootstrap demonstration.
- Interactive simulation laboratory.
- Adjustable sample sizes and bootstrap repetitions.
- Confidence interval comparisons.
- Visualization of simulation results.
- Real-world dataset analysis.

### Run the Application

```bash
streamlit run app.py
```

---

## Installation and Setup

### Requirements

- Python 3.x
- pip
- Required Python libraries

### 1. Clone the Repository

```bash
git clone https://github.com/aashir-hassan29/bootstrap-vs-textbook-cis.git
```

### 2. Navigate to the Project

```bash
cd bootstrap-vs-textbook-cis
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

---

## Running Experiments

The project supports reproducing the simulation results.

Run the experiments using:

```bash
python run_experiments.py main --dists Normal Exponential Uniform
```

```bash
python run_experiments.py main --dists "Student t (df=3)" "Contaminated normal" "Lognormal (extension)"
```

Merge the results:

```bash
python run_experiments.py main --merge
```

Run the outlier study:

```bash
python run_experiments.py outliers
```

Run the real-world data experiment:

```bash
python run_experiments.py realdata
```

Generate figures:

```bash
python make_figures.py
```

---

## Project Structure

```text
bootstrap-vs-textbook-cis/
│
├── app.py
│
├── bootci/
│   ├── __init__.py
│   ├── distributions.py
│   ├── methods.py
│   └── simulate.py
│
├── data/
│   └── insurance.csv
│
├── docs/
│   └── half_page_plan.md
│
├── figures/
│   ├── fig1_distributions.png
│   ├── fig2_coverage_by_n.png
│   ├── fig3_coverage_difference.png
│   ├── fig4_width_ratio.png
│   ├── fig5_miss_asymmetry.png
│   ├── fig6_outlier_width.png
│   ├── fig7_bootstrap_demo.png
│   ├── fig8_intervals_exponential.png
│   └── fig9_realdata_coverage.png
│
├── results/
│   ├── parts/
│   ├── outlier_study.csv
│   ├── paired.csv
│   ├── realdata_paired.csv
│   ├── realdata_summary.csv
│   └── summary.csv
│
├── tests/
│   ├── smoke_test_app.py
│   └── test_methods.py
│
├── make_figures.py
├── run_experiments.py
├── requirements.txt
└── README.md
```

---

## Testing and Validation

The project includes validation tests to check the accuracy of the implemented statistical methods.

Run the method validation tests:

```bash
python tests/test_methods.py
```

Run the application smoke tests:

```bash
python tests/smoke_test_app.py
```

Validation includes:

- Comparison of Student-t intervals against SciPy.
- Hand-calculated statistical examples.
- Comparison of bootstrap implementations against SciPy.
- Bootstrap standard error validation.
- Reproducibility checks using a fixed random seed.

## Limitations

- The analysis focuses only on population means.
- Only 95% confidence intervals are included in the saved simulation grid.
- Bootstrap-t and other bootstrap variants are not included.
- Contamination is modeled symmetrically.
- BCa performance under heavy-tailed distributions requires further investigation.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computations |
| Pandas | Dataset processing |
| SciPy | Statistical calculations |
| Matplotlib | Data visualization |
| Streamlit | Interactive web application |

## Conclusion

This project demonstrates that no single confidence interval method performs equally well under every data distribution and sample size.

The Student-t, Percentile Bootstrap, and BCa Bootstrap methods each have different strengths and limitations. Simulation experiments provide a practical way to understand these differences and evaluate statistical methods under controlled conditions.

The results highlight the importance of understanding data characteristics before selecting a confidence interval estimation method.

---

**Project:** Bootstrap vs Textbook Confidence Intervals  
**Course:** Probability and Statistics  
**Repository:** [GitHub Repository](https://github.com/aashir-hassan29/bootstrap-vs-textbook-cis)
