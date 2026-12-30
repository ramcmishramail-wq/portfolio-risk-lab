"""Performance and risk statistics for a series of periodic returns."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def annual_return(returns: pd.Series, periods_per_year: int) -> float:
    """Compound annual growth rate."""
    return float(np.exp(np.log1p(returns).mean() * periods_per_year) - 1)


def after_inflation(returns: pd.Series, inflation: pd.Series) -> pd.Series:
    """Growth in what the money can buy, for the periods in `returns`."""
    return ((1 + returns) / (1 + inflation.loc[returns.index]) - 1).rename(returns.name)


def annual_volatility(returns: pd.Series, periods_per_year: int) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, risk_free: pd.Series | float, periods_per_year: int) -> float:
    """Annualised mean excess return over its standard deviation."""
    excess = returns - risk_free
    deviation = excess.std(ddof=1)
    if deviation < 1e-12:
        return float("nan")
    return float(excess.mean() / deviation * np.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, risk_free: pd.Series | float, periods_per_year: int) -> float:
    """Like Sharpe, but only shortfalls below the risk-free rate count as risk."""
    excess = returns - risk_free
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    if downside < 1e-12:
        return float("nan")
    return float(excess.mean() / downside * np.sqrt(periods_per_year))


def wealth(returns: pd.Series) -> pd.Series:
    """Value of 1 invested at the start, at the end of each period."""
    return (1 + returns).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    """Loss from the highest value so far, counting the starting value as a high."""
    value = wealth(returns)
    return value / value.cummax().clip(lower=1.0) - 1


def value_at_risk(returns: pd.Series, level: float = 0.95) -> float:
    """Empirical one-period VaR, as a positive loss."""
    return float(-np.quantile(returns, 1 - level))


def expected_shortfall(returns: pd.Series, level: float = 0.95) -> float:
    """Average loss over the worst (1 - level) share of periods, as a positive loss.

    The observation on the boundary is weighted by the fraction of it needed, so
    the tail always holds exactly (1 - level) of the probability.
    """
    losses = np.sort(-np.asarray(returns, dtype=float))[::-1]
    tail = (1 - level) * len(losses)
    whole = int(np.floor(tail + 1e-9))
    total = losses[:whole].sum()
    if whole < len(losses):
        total += max(tail - whole, 0.0) * losses[whole]
    return float(total / tail)


def drawdown_table(returns: pd.Series, top: int = 5) -> pd.DataFrame:
    """The deepest separate drawdowns with their peak, trough and recovery dates."""
    under = drawdown(returns)
    rows = []
    start: int | None = None
    for i, depth in enumerate([*under.to_numpy(), 0.0]):
        if depth < 0 and start is None:
            start = i
        elif depth >= 0 and start is not None:
            window = under.iloc[start:i]
            rows.append(
                {
                    "peak": under.index[start - 1] if start > 0 else pd.NaT,
                    "trough": window.idxmin(),
                    "recovery": under.index[i] if i < len(under) else pd.NaT,
                    "depth": float(window.min()),
                    "periods": i - start + (1 if i < len(under) else 0),
                }
            )
            start = None
    columns = ["peak", "trough", "recovery", "depth", "periods"]
    table = pd.DataFrame(rows, columns=columns)
    return table.sort_values("depth", kind="stable").head(top).reset_index(drop=True)


def summary(
    returns: pd.Series, risk_free: pd.Series | float = 0.0, periods_per_year: int = 252
) -> dict[str, float]:
    """Headline statistics as plain numbers."""
    worst = float(drawdown(returns).min())
    growth = annual_return(returns, periods_per_year)
    return {
        "annual_return": growth,
        "annual_volatility": annual_volatility(returns, periods_per_year),
        "sharpe": sharpe_ratio(returns, risk_free, periods_per_year),
        "sortino": sortino_ratio(returns, risk_free, periods_per_year),
        "max_drawdown": worst,
        "calmar": growth / -worst if worst < 0 else float("nan"),
        "var_95": value_at_risk(returns),
        "es_95": expected_shortfall(returns),
        "worst_period": float(returns.min()),
        "skew": float(returns.skew()),
        "excess_kurtosis": float(returns.kurt()),
    }


def stationary_bootstrap_indices(
    n: int, size: int, mean_block: float, rng: np.random.Generator, paths: int = 1
) -> np.ndarray:
    """Politis-Romano resampling: blocks of random length, wrapping at the end.

    Returns an array of shape (paths, size). Blocks keep the short-run dependence
    (such as volatility clustering) that drawing single periods would destroy.
    """
    if mean_block < 1:
        raise ValueError("mean_block must be at least 1")
    new_block = rng.random((paths, size)) < 1 / mean_block
    new_block[:, 0] = True
    starts = rng.integers(0, n, (paths, size))
    positions = np.arange(size)
    block_start = np.maximum.accumulate(np.where(new_block, positions, 0), axis=1)
    return (np.take_along_axis(starts, block_start, axis=1) + positions - block_start) % n


def bootstrap_difference(
    a: pd.Series,
    b: pd.Series,
    statistic: Callable[[np.ndarray], np.ndarray],
    *,
    samples: int = 2000,
    mean_block: float = 12.0,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """statistic(a) - statistic(b) with a paired bootstrap percentile interval.

    `statistic` maps an array of shape (..., periods) to shape (...).
    """
    joint = pd.concat([a, b], axis=1).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    draws = stationary_bootstrap_indices(len(joint), len(joint), mean_block, rng, samples)
    differences = statistic(joint[draws, 0]) - statistic(joint[draws, 1])
    tail = (1 - level) / 2
    low, high = np.quantile(differences, [tail, 1 - tail])
    return float(statistic(joint[:, 0]) - statistic(joint[:, 1])), float(low), float(high)


def sharpe_difference(
    a: pd.Series,
    b: pd.Series,
    risk_free: pd.Series | float,
    periods_per_year: int,
    **options: float,
) -> tuple[float, float, float]:
    """Difference in annualised Sharpe ratio with a 95% bootstrap interval."""

    def sharpe(x: np.ndarray) -> np.ndarray:
        return x.mean(axis=-1) / x.std(axis=-1, ddof=1) * np.sqrt(periods_per_year)

    return bootstrap_difference(a - risk_free, b - risk_free, sharpe, **options)  # type: ignore[arg-type]
