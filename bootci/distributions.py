"""Data-generating distributions with KNOWN population means (needed to judge coverage)."""
from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class Dist:
    name: str
    true_mean: float
    sampler: Callable      # sampler(rng, size) -> ndarray of that shape
    skewness: str          # theoretical, for the report table
    excess_kurtosis: str
    note: str = ""


def _contaminated(rng, size, eps=0.10, scale=5.0):
    """Tukey contaminated normal: (1-eps) N(0,1) + eps N(0, scale^2)."""
    z = rng.normal(size=size)
    return z * np.where(rng.random(size) < eps, scale, 1.0)


DISTRIBUTIONS = {
    "Normal": Dist("Normal", 0.0, lambda r, s: r.normal(0, 1, s), "0", "0",
                   "N(0,1). Textbook ideal: t interval is exact."),
    "Exponential": Dist("Exponential", 1.0, lambda r, s: r.exponential(1.0, s), "2", "6",
                        "Exp(rate 1). Right-skewed."),
    "Uniform": Dist("Uniform", 0.5, lambda r, s: r.random(s), "0", "-1.2",
                    "U(0,1). Symmetric, light tails."),
    "Student t (df=3)": Dist("Student t (df=3)", 0.0, lambda r, s: r.standard_t(3, s),
                             "undefined", "infinite",
                             "Heavy tails; variance is finite (=3) but 4th moment is not."),
    "Contaminated normal": Dist("Contaminated normal", 0.0, _contaminated, "0", "13.45",
                                "90% N(0,1) + 10% N(0,5^2): occasional extreme values."),
    "Lognormal (extension)": Dist("Lognormal (extension)", float(np.exp(0.5)),
                                  lambda r, s: r.lognormal(0, 1, s), "6.18", "110.9",
                                  "exp(N(0,1)). Extreme right skew; extra stress test."),
}


def empirical_dist(values, name="Empirical"):
    """Treat an observed data column as the population (resample it with replacement)."""
    v = np.asarray(values, dtype=float)
    return Dist(name, float(v.mean()), lambda r, s: v[r.integers(0, len(v), size=s)],
                "empirical", "empirical", f"Population = {len(v)} observed values.")
