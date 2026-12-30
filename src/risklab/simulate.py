"""Simulated futures for a portfolio with regular saving or spending."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from risklab.metrics import stationary_bootstrap_indices


@dataclass(frozen=True)
class Projection:
    """Simulated portfolio values, one row per path and one column per period."""

    values: np.ndarray  # shape (paths, periods + 1); column 0 is the start
    paid_in: np.ndarray  # total put in (or taken out) by each period

    def quantiles(self, levels: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)) -> pd.DataFrame:
        return pd.DataFrame(np.quantile(self.values, levels, axis=0).T, columns=list(levels))

    def chance_of(self, goal: float) -> float:
        """Share of paths that end at or above `goal`."""
        return float(np.mean(self.values[:, -1] >= goal))

    @property
    def chance_of_ruin(self) -> float:
        """Share of paths in which the money runs out."""
        return float(np.mean((self.values[:, 1:] <= 0).any(axis=1)))


def project(
    returns: pd.Series,
    *,
    periods: int,
    start: float = 10_000.0,
    contribution: float = 0.0,
    paths: int = 5000,
    mean_block: float = 12.0,
    seed: int = 0,
) -> Projection:
    """Resample blocks of past returns into `paths` possible futures.

    `contribution` is added at the end of each period; negative means spending. A
    path that hits zero stays there. The method assumes the future is drawn from
    the same history, which is its main weakness.
    """
    if periods < 1 or paths < 1:
        raise ValueError("periods and paths must be at least 1.")
    if start < 0 or (start == 0 and contribution <= 0):
        raise ValueError("Start with some money or make regular contributions.")
    x = returns.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = x[stationary_bootstrap_indices(len(x), periods, mean_block, rng, paths)]
    values = np.empty((paths, periods + 1))
    values[:, 0] = start
    alive = np.ones(paths, dtype=bool)
    for t in range(periods):
        after = values[:, t] * (1 + draws[:, t]) + contribution
        alive &= after > 0
        values[:, t + 1] = np.where(alive, after, 0.0)
    return Projection(values, start + contribution * np.arange(periods + 1))
