"""Covariance estimators. Each takes periodic returns and gives a per-period matrix."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def sample(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.cov()


def ewma(returns: pd.DataFrame, half_life: float | None = None) -> pd.DataFrame:
    """Recent periods count more. The default half-life is a quarter of the window."""
    n = len(returns)
    half_life = half_life or n / 4
    weights = 0.5 ** (np.arange(n)[::-1] / half_life)
    weights /= weights.sum()
    x = returns.to_numpy()
    centred = x - weights @ x
    # Dividing by 1 - sum(w^2) removes the bias from estimating the mean.
    cov = (centred * weights[:, None]).T @ centred / (1 - np.sum(weights**2))
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def ledoit_wolf(returns: pd.DataFrame) -> pd.DataFrame:
    """Shrink the sample covariance towards equal variances and no correlation.

    Ledoit and Wolf (2004), "A well-conditioned estimator for large-dimensional
    covariance matrices". The shrinkage strength is estimated from the data.
    """
    return pd.DataFrame(
        _ledoit_wolf(returns.to_numpy())[0], index=returns.columns, columns=returns.columns
    )


def _ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, float]:
    n, p = x.shape
    x = x - x.mean(axis=0)
    s = x.T @ x / n
    target = np.eye(p) * np.trace(s) / p
    distance = np.sum((s - target) ** 2)
    squared = x**2
    noise = (np.sum(squared.T @ squared) / n - np.sum(s**2)) / n
    shrinkage = 0.0 if distance <= 0 else float(np.clip(noise / distance, 0.0, 1.0))
    return shrinkage * target + (1 - shrinkage) * s, shrinkage


ESTIMATORS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "sample": sample,
    "ewma": ewma,
    "ledoit-wolf": ledoit_wolf,
}


def correlation(cov: pd.DataFrame) -> pd.DataFrame:
    deviation = np.sqrt(np.diag(cov))
    corr = np.clip(cov.to_numpy() / np.outer(deviation, deviation), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return pd.DataFrame(corr, index=cov.index, columns=cov.columns)
