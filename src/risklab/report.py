"""Build a single-file interactive HTML report. It needs no network to open."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from importlib.resources import files

import numpy as np
import pandas as pd

from risklab import __version__, metrics, robustness, simulate, stress, var
from risklab.backtest import walk_forward
from risklab.covariance import correlation, ledoit_wolf
from risklab.data import Dataset
from risklab.optimize import (
    CUSTOM,
    CUSTOM_LABEL,
    STRATEGIES,
    efficient_frontier,
    fixed_strategy,
    make_strategy,
    risk_contributions,
)

BENCHMARK = robustness.BENCHMARK
CHART_VAR_MODEL = "filtered"
PROJECTION_YEARS = 10


def _numbers(values: object, digits: int = 5) -> list[float | None]:
    array = np.asarray(values, dtype=float).ravel()
    return [round(float(v), digits) if math.isfinite(v) else None for v in array]


def _dates(index: pd.Index) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.DatetimeIndex(index)]


def _clean(record: dict) -> dict:
    """Make a record of statistics JSON-safe: no NaN, no NumPy types."""
    out: dict = {}
    for key, value in record.items():
        if isinstance(value, (pd.Timestamp, type(pd.NaT))):
            out[key] = None if pd.isna(value) else value.strftime("%Y-%m-%d")
        elif isinstance(value, (bool, np.bool_)):
            out[key] = bool(value)
        elif isinstance(value, (int, float, np.number)):
            out[key] = round(float(value), 6) if math.isfinite(value) else None
        else:
            out[key] = value
    return out


def build_payload(
    dataset: Dataset,
    *,
    cov: str = "ledoit-wolf",
    cost_bps: float = 10.0,
    var_level: float = 0.95,
    settings_grid: bool = False,
    custom: Mapping[str, float] | None = None,
) -> dict:
    """Run every analysis and return plain data for the page.

    `settings_grid` repeats every backtest with nine combinations of lookback and
    rebalancing, which takes several times longer. `custom` adds a
    portfolio of fixed weights to the comparison.
    """
    ppy = dataset.periods_per_year
    results = {
        name: walk_forward(dataset, make_strategy(name, cov=cov), cost_bps=cost_bps)
        for name in STRATEGIES
    }
    labels = dict(STRATEGIES)
    if custom:
        results[CUSTOM] = walk_forward(dataset, fixed_strategy(custom), cost_bps=cost_bps)
        labels[CUSTOM] = CUSTOM_LABEL
    benchmark = results[BENCHMARK]
    adjusted = robustness.adjusted_p_values(results, samples=1000)["adjusted_p"]
    periods = robustness.by_period(results)
    grid = _settings_grid(dataset, cov, cost_bps) if settings_grid else None
    tested = len(benchmark.returns)
    var_window = min(dataset.lookback, tested // 2)
    if var_window < 20:
        raise ValueError(
            f"Only {tested} periods are left after the first {dataset.lookback}-period estimation "
            "window. The report needs at least 40 to test the VaR forecasts."
        )
    recent_cov = ledoit_wolf(dataset.returns.iloc[-dataset.lookback :])
    horizons = {252: (1, 5, 21, 252), 52: (1, 4, 13, 52), 12: (1, 3, 6, 12)}.get(ppy, (1, 2, 4))

    strategies = {}
    for name, result in results.items():
        table = var.forecast(result.returns, CHART_VAR_MODEL, level=var_level, window=var_window)
        checks = var.compare(result.returns, level=var_level, window=var_window)
        latest = result.weights.iloc[-1]
        real = (
            None
            if dataset.inflation is None
            else metrics.after_inflation(result.returns, dataset.inflation)
        )
        projection = simulate.project(
            result.returns if real is None else real,
            periods=PROJECTION_YEARS * ppy,
            start=100.0,
            paths=2000,
            mean_block=max(ppy / 12, 6),
        )
        # Monthly points are plenty for a ten-year fan.
        step = max(ppy // 12, 1)
        fan = projection.quantiles().iloc[::step]
        difference = (
            None
            if name == BENCHMARK
            else _numbers(
                metrics.sharpe_difference(
                    result.returns, benchmark.returns, result.risk_free, ppy, samples=1000
                ),
                3,
            )
        )
        strategies[name] = {
            "label": labels[name],
            "stats": _clean(result.summary()),
            "real_return": None if real is None else round(metrics.annual_return(real, ppy), 6),
            "sharpe_difference": difference,
            "adjusted_p": None if name == BENCHMARK else round(float(adjusted[name]), 4),
            "break_even_bps": None
            if name == BENCHMARK
            else _cost_label(robustness.break_even_cost(result, benchmark)),
            "by_period": _numbers(periods[name], 3) if len(periods) else [],
            "growth": _numbers(metrics.wealth(result.returns), 4),
            "drawdown": _numbers(metrics.drawdown(result.returns), 4),
            "drawdowns": [
                _clean(r) for r in metrics.drawdown_table(result.returns).to_dict("records")
            ],
            "weights": [_numbers(row, 4) for row in result.weights.to_numpy()],
            "risk_share": _numbers(risk_contributions(latest, recent_cov), 4),
            "var": _numbers(table["var"]),
            "breach": [int(i) for i in np.flatnonzero(table["breach"])],
            "returns": _numbers(result.returns),
            "var_tests": [
                {"model": var.MODELS[str(m)][0], **_clean(dict(row))}
                for m, row in checks.iterrows()
            ],
            "stress": [
                {"name": str(k), **_clean(dict(row))}
                for k, row in stress.replay(dataset, latest).iterrows()
            ],
            "worst": [
                _clean(r) for r in stress.worst_windows(result.returns, horizons).to_dict("records")
            ],
            "fan": [_numbers(row, 2) for row in fan.to_numpy()],
            "chance_of_loss": 1 - projection.chance_of(100.0),
        }

    mean, full_cov = dataset.returns.mean(), dataset.returns.cov()
    frontier = efficient_frontier(mean, full_cov, points=30)
    return {
        "name": dataset.name,
        "description": dataset.description or f"Prices from {dataset.name}",
        "caveats": list(dataset.caveats),
        "version": __version__,
        "periods_per_year": ppy,
        "lookback": dataset.lookback,
        "rebalance_every": dataset.rebalance_every,
        "cost_bps": cost_bps,
        "cov": cov,
        "var_level": var_level,
        "var_model": var.MODELS[CHART_VAR_MODEL][0],
        "var_window": var_window,
        "benchmark": BENCHMARK,
        "real": dataset.inflation is not None,
        "projection_years": PROJECTION_YEARS,
        "assets": [str(c) for c in dataset.prices.columns],
        "dates": _dates(benchmark.returns.index),
        "rebalances": _dates(benchmark.weights.index),
        "first_data": _dates(dataset.prices.index[:1])[0],
        "correlation": [_numbers(r, 3) for r in correlation(full_cov).to_numpy()],
        "frontier": {
            "x": _numbers(frontier["volatility"] * np.sqrt(ppy)),
            "y": _numbers(frontier["return"] * ppy),
            "asset_x": _numbers(np.sqrt(np.diag(full_cov) * ppy)),
            "asset_y": _numbers(mean * ppy),
        },
        "blocks": [str(label) for label in periods.index],
        "grid": grid,
        "strategies": strategies,
    }


def _cost_label(bps: float) -> str:
    """Words for the cost level at which the advantage over the benchmark is gone."""
    if bps == 0:
        return "none"
    return "over 1,000" if math.isinf(bps) else f"{bps:.0f}"


def _settings_grid(dataset: Dataset, cov: str, cost_bps: float) -> dict | None:
    """Half, normal and double the usual lookback and rebalancing gap."""
    base = dataset.lookback
    # Doubling is kept only if it still leaves half of the history to test on.
    longest = 2 * base if 4 * base <= len(dataset.returns) else int(1.5 * base)
    if longest >= len(dataset.returns) // 2:
        return None
    lookbacks = [base // 2, base, longest]
    every = dataset.rebalance_every
    rebalances = sorted({max(every // 3, 1), every, every * 3})
    names = [name for name in STRATEGIES if name != BENCHMARK]
    table = robustness.sensitivity(
        dataset, names, lookbacks=lookbacks, rebalances=rebalances, cov=cov, cost_bps=cost_bps
    )
    return {
        "lookbacks": lookbacks,
        "rebalances": rebalances,
        "values": {name: _numbers(table[name], 3) for name in names},
    }


def render(payload: dict) -> str:
    template = files("risklab").joinpath("templates/report.html").read_text(encoding="utf-8")
    # "<" is escaped so that no asset name can close the script element.
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return template.replace("__PAYLOAD__", data)


def build_report(dataset: Dataset, **options: object) -> str:
    return render(build_payload(dataset, **options))  # type: ignore[arg-type]
