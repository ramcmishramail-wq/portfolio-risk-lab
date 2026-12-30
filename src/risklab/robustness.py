"""Would the backtest's conclusion survive a second look?

Four ways to doubt it: many strategies were tried, the settings were arbitrary,
one period may drive the result, and trading may cost more than assumed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from risklab.backtest import BacktestResult, walk_forward
from risklab.data import Dataset
from risklab.metrics import sharpe_ratio, stationary_bootstrap_indices
from risklab.optimize import make_strategy

BENCHMARK = "equal-weight"


def adjusted_p_values(
    results: Mapping[str, BacktestResult],
    *,
    benchmark: str = BENCHMARK,
    samples: int = 2000,
    mean_block: float = 12.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Test every Sharpe ratio against the benchmark's, allowing for the number of tests.

    Romano and Wolf (2005) step-down: a strategy's statistic is compared with the
    largest one that luck produces across all strategies still in play. All
    strategies share each bootstrap draw, so the method knows how alike they are
    and is less strict than Bonferroni. `p_value` ignores the other tests and
    `adjusted_p` controls the chance of even one false discovery.
    """
    names = [name for name in results if name != benchmark]
    base = results[benchmark]
    scale = np.sqrt(base.periods_per_year)
    excess = np.column_stack(
        [(results[k].returns - results[k].risk_free).to_numpy() for k in [benchmark, *names]]
    )

    def gaps(x: np.ndarray) -> np.ndarray:
        sharpe = x.mean(axis=-2) / x.std(axis=-2, ddof=1) * scale
        return sharpe[..., 1:] - sharpe[..., :1]

    observed = gaps(excess)
    rng = np.random.default_rng(seed)
    n = len(excess)
    drawn = []
    # Batches keep memory modest on long daily histories.
    for size in [100] * (samples // 100) + ([samples % 100] if samples % 100 else []):
        drawn.append(gaps(excess[stationary_bootstrap_indices(n, n, mean_block, rng, size)]))
    draws = np.vstack(drawn)
    error = draws.std(axis=0, ddof=1)
    statistic = np.abs(observed) / error
    null = np.abs(draws - observed) / error

    def p_value(luck: np.ndarray, seen: float) -> float:
        return float((np.sum(luck >= seen) + 1) / (samples + 1))

    single = [p_value(null[:, i], statistic[i]) for i in range(len(names))]
    adjusted = np.empty(len(names))
    order = np.argsort(-statistic)
    floor = 0.0
    for step, i in enumerate(order):
        floor = max(floor, p_value(null[:, order[step:]].max(axis=1), statistic[i]))
        adjusted[i] = floor
    return pd.DataFrame(
        {"sharpe_difference": observed, "p_value": single, "adjusted_p": adjusted}, index=names
    )


def sensitivity(
    dataset: Dataset,
    names: Sequence[str],
    *,
    lookbacks: Sequence[int],
    rebalances: Sequence[int],
    cov: str = "ledoit-wolf",
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """Sharpe ratio of each strategy minus equal weight's for every pair of settings.

    Every run holds the same dates, starting after the longest lookback, so the
    differences come from the settings and not from the period. Returns one row
    per (lookback, rebalance_every) and one column per strategy.
    """
    start = max(lookbacks)
    rows = {}
    for lookback in lookbacks:
        for every in rebalances:
            sharpe = {}
            for name in dict.fromkeys([BENCHMARK, *names]):
                result = walk_forward(
                    dataset,
                    make_strategy(name, cov=cov),
                    lookback=lookback,
                    rebalance_every=every,
                    cost_bps=cost_bps,
                    start=start,
                )
                sharpe[name] = sharpe_ratio(
                    result.returns, result.risk_free, result.periods_per_year
                )
            rows[lookback, every] = {
                k: v - sharpe[BENCHMARK] for k, v in sharpe.items() if k != BENCHMARK
            }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(rows, names=["lookback", "rebalance_every"])
    return table


def by_period(results: Mapping[str, BacktestResult], years: int = 10) -> pd.DataFrame:
    """Sharpe ratio of each strategy in each block of calendar years.

    Blocks holding less than two years of data are left out as too noisy.
    """
    rows: dict[str, dict[str, float]] = {}
    for name, result in results.items():
        block = pd.DatetimeIndex(result.returns.index).year // years * years
        for _, part in result.returns.groupby(block):
            if len(part) < 2 * result.periods_per_year:
                continue
            label = f"{part.index[0].year}-{part.index[-1].year}"
            free = result.risk_free.loc[part.index]
            rows.setdefault(label, {})[name] = sharpe_ratio(part, free, result.periods_per_year)
    return pd.DataFrame.from_dict(rows, orient="index")


def break_even_cost(
    result: BacktestResult, benchmark: BacktestResult, limit_bps: float = 1000.0
) -> float:
    """Trading cost in basis points at which the Sharpe advantage disappears.

    Both sides pay the same rate. Gives 0 when there is no advantage even for
    free, and infinity when one remains at `limit_bps`.
    """

    def advantage(cost: float) -> float:
        ppy = result.periods_per_year
        return sharpe_ratio(result.with_cost(cost), result.risk_free, ppy) - sharpe_ratio(
            benchmark.with_cost(cost), benchmark.risk_free, ppy
        )

    if advantage(0.0) <= 0:
        return 0.0
    if advantage(limit_bps) > 0:
        return float("inf")
    return float(brentq(advantage, 0.0, limit_bps, xtol=0.01))
