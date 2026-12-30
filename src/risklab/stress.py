"""Stress tests: replay past crises and work through hypothetical shocks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from risklab.data import Dataset


def replay(dataset: Dataset, weights: pd.Series) -> pd.DataFrame:
    """Loss from holding fixed starting weights through each named episode.

    Buy and hold from the first date to the last, with one contribution column per
    asset. The contributions add up to the portfolio result.
    """
    prices = dataset.prices
    rows = {}
    for name, (start, end) in dataset.episodes.items():
        window = prices.loc[start:end]
        if len(window) < 2:
            continue
        moves = window.iloc[-1] / window.iloc[0] - 1
        parts = weights.reindex(prices.columns) * moves
        rows[name] = {
            "start": window.index[0],
            "end": window.index[-1],
            "portfolio": float(parts.sum()),
            **parts.to_dict(),
        }
    columns = ["start", "end", "portfolio", *prices.columns]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns)


def worst_windows(returns: pd.Series, horizons: tuple[int, ...]) -> pd.DataFrame:
    """The worst run of each length anywhere in the history."""
    level = pd.concat([pd.Series([1.0]), (1 + returns).cumprod()], ignore_index=True)
    rows = []
    for horizon in horizons:
        if horizon > len(returns):
            continue
        change = level / level.shift(horizon) - 1
        end = int(change.idxmin())
        rows.append(
            {
                "periods": horizon,
                "first": returns.index[end - horizon],
                "last": returns.index[end - 1],
                "return": float(change.iloc[end]),
            }
        )
    return pd.DataFrame(rows, columns=["periods", "first", "last", "return"])


def shock(weights: pd.Series, cov: pd.DataFrame, moves: dict[str, float]) -> pd.DataFrame:
    """Expected effect of given moves in some assets on the whole portfolio.

    Assets that are not named move by their conditional expectation given the
    shock, using past covariances (a linear, zero-mean model). Real crises often
    raise correlations, so this can understate the damage.
    """
    unknown = [name for name in moves if name not in cov.index]
    if unknown:
        raise ValueError(f"Unknown asset: {', '.join(unknown)}. Known: {', '.join(cov.index)}.")
    if not moves:
        raise ValueError("Give at least one asset to shock.")
    named = list(moves)
    given = pd.Series(moves, dtype=float)
    block = cov.loc[named, named].to_numpy()
    beta = np.linalg.lstsq(block, cov.loc[named].to_numpy(), rcond=None)[0].T
    implied = pd.Series(beta @ given.to_numpy(), index=cov.index)
    implied[named] = given
    table = pd.DataFrame({"weight": weights.reindex(cov.index), "move": implied})
    table["contribution"] = table["weight"] * table["move"]
    table["shocked"] = table.index.isin(named)
    return table
