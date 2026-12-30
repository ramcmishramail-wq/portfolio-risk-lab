"""Walk-forward backtesting without look-ahead."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from risklab import metrics
from risklab.data import Dataset
from risklab.optimize import Strategy


@dataclass(frozen=True)
class BacktestResult:
    """Everything a backtest produced, after costs unless named otherwise."""

    returns: pd.Series
    gross_returns: pd.Series
    weights: pd.DataFrame  # target weights on each rebalance, indexed by first period held
    turnover: pd.Series  # sum of absolute trades on each rebalance, as a share of value
    risk_free: pd.Series
    periods_per_year: int

    @property
    def annual_turnover(self) -> float:
        """Average traded value per year, leaving out the initial purchase."""
        years = len(self.returns) / self.periods_per_year
        return float(self.turnover.iloc[1:].sum() / years)

    def with_cost(self, cost_bps: float) -> pd.Series:
        """Net returns at another cost level. Exact, because costs never affect the weights."""
        cost = self.turnover.reindex(self.gross_returns.index, fill_value=0.0) * cost_bps / 1e4
        return ((1 - cost) * (1 + self.gross_returns) - 1).rename("return")

    def summary(self) -> dict[str, float]:
        stats = metrics.summary(self.returns, self.risk_free, self.periods_per_year)
        stats["annual_turnover"] = self.annual_turnover
        return stats


def walk_forward(
    dataset: Dataset,
    strategy: Strategy,
    *,
    lookback: int | None = None,
    rebalance_every: int | None = None,
    cost_bps: float = 10.0,
    start: int | None = None,
) -> BacktestResult:
    """Re-estimate on the last `lookback` periods, hold, and repeat.

    The weights held over period t are chosen from periods t-lookback to t-1.
    Between rebalances the weights drift with the market. Costs are charged on
    the value actually traded, including the first purchase. `start` is the first
    period to hold; set it to compare different lookbacks over the same dates.
    """
    returns, risk_free = dataset.returns, dataset.risk_free
    lookback = lookback or dataset.lookback
    every = rebalance_every or dataset.rebalance_every
    if lookback < 2 or every < 1:
        raise ValueError("lookback must be at least 2 and rebalance_every at least 1.")
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative.")
    if len(returns) <= lookback:
        raise ValueError(
            f"The data has {len(returns)} periods, but a lookback of {lookback} needs more."
        )

    first = lookback if start is None else start
    if not lookback <= first < len(returns):
        raise ValueError(f"start must be between {lookback} and {len(returns) - 1}.")

    values = returns.to_numpy()
    n = returns.shape[1]
    held = np.zeros(n)
    gross, net = [], []
    targets, trades, dates = [], [], []
    for t in range(first, len(returns)):
        cost = 0.0
        if (t - first) % every == 0:
            past_free = float(risk_free.iloc[t - lookback : t].mean())
            target = strategy(returns.iloc[t - lookback : t], past_free)
            target = target.reindex(returns.columns).to_numpy(dtype=float)
            if not np.isfinite(target).all() or abs(target.sum() - 1) > 1e-6:
                raise ValueError(f"The strategy gave invalid weights on {returns.index[t].date()}.")
            traded = float(np.abs(target - held).sum())
            cost = traded * cost_bps / 1e4
            targets.append(target)
            trades.append(traded)
            dates.append(returns.index[t])
            held = target
        growth = 1 + float(held @ values[t])
        gross.append(growth - 1)
        net.append((1 - cost) * growth - 1)
        held = held * (1 + values[t]) / growth

    index = returns.index[first:]
    when = pd.DatetimeIndex(dates, name="date")
    return BacktestResult(
        returns=pd.Series(net, index=index, name="return"),
        gross_returns=pd.Series(gross, index=index, name="gross_return"),
        weights=pd.DataFrame(targets, index=when, columns=returns.columns),
        turnover=pd.Series(trades, index=when, name="turnover"),
        risk_free=risk_free.loc[index],
        periods_per_year=dataset.periods_per_year,
    )
