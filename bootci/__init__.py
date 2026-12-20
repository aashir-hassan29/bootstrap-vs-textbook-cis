"""bootci: t-interval vs bootstrap confidence intervals for the mean (simulation study)."""
from .methods import t_interval, all_intervals, METHODS
from .distributions import DISTRIBUTIONS, Dist, empirical_dist
from .simulate import simulate_config, simulate_intervals, run_grid

__all__ = ["t_interval", "all_intervals", "METHODS", "DISTRIBUTIONS", "Dist",
           "empirical_dist", "simulate_config", "simulate_intervals", "run_grid"]
