import numpy as np
import pandas as pd
import pytest

from risklab import experiment, robustness
from risklab.backtest import BacktestResult, walk_forward
from risklab.metrics import sharpe_ratio
from risklab.optimize import make_strategy
from tests.conftest import make_dataset


def result_of(values, turnover=0.0):
    index = pd.bdate_range("2015-01-01", periods=len(values))
    returns = pd.Series(values, index=index)
    return BacktestResult(
        returns=returns,
        gross_returns=returns,
        weights=pd.DataFrame(1.0, index=index[::20], columns=["A"]),
        turnover=pd.Series(turnover, index=index[::20]),
        risk_free=pd.Series(0.0, index=index),
        periods_per_year=252,
    )


def test_adjusted_p_never_falls_below_the_plain_one_and_keeps_order():
    rng = np.random.default_rng(0)
    common = rng.normal(0, 0.01, 800)
    results = {"equal-weight": result_of(common)}
    for i in range(5):
        results[f"s{i}"] = result_of(common + rng.normal(0.0001 * i, 0.003, 800))
    table = robustness.adjusted_p_values(results, samples=500)
    assert (table["adjusted_p"] >= table["p_value"] - 1e-12).all()
    ranked = table.sort_values("p_value")["adjusted_p"]
    assert (np.diff(ranked) >= -0.02).all()


def test_adjustment_controls_false_discoveries_where_plain_tests_do_not():
    rng = np.random.default_rng(1)
    plain = adjusted = 0
    trials = 150
    for _ in range(trials):
        common = rng.normal(0, 0.01, 300)
        # Eight strategies with exactly the benchmark's true Sharpe ratio of zero.
        results = {"equal-weight": result_of(common)}
        for i in range(8):
            results[f"s{i}"] = result_of(0.8 * common + rng.normal(0, 0.006, 300))
        table = robustness.adjusted_p_values(results, samples=300, mean_block=2)
        plain += table["p_value"].min() < 0.05
        adjusted += table["adjusted_p"].min() < 0.05
    assert plain / trials > 0.15
    assert adjusted / trials < 0.11


def test_adjustment_still_finds_a_real_edge():
    rng = np.random.default_rng(2)
    common = rng.normal(0, 0.01, 1500)
    results = {
        "equal-weight": result_of(common),
        "good": result_of(common + 0.0015),
        "same": result_of(common + rng.normal(0, 0.002, 1500)),
    }
    table = robustness.adjusted_p_values(results, samples=500)
    assert table.loc["good", "adjusted_p"] < 0.01
    assert table.loc["same", "adjusted_p"] > 0.05


def test_with_cost_equals_running_the_backtest_again(random_returns):
    data = make_dataset(random_returns)
    strategy = make_strategy("max-sharpe")
    cheap, dear = (walk_forward(data, strategy, cost_bps=c) for c in (0, 35))
    np.testing.assert_allclose(cheap.with_cost(35), dear.returns, atol=1e-14)


def test_break_even_cost_removes_the_advantage():
    rng = np.random.default_rng(3)
    base = rng.normal(0.0003, 0.01, 2000)
    benchmark, busy = result_of(base), result_of(base + 0.0004, turnover=1.0)
    cost = robustness.break_even_cost(busy, benchmark)
    assert 0 < cost < 1000
    assert sharpe_ratio(busy.with_cost(cost), 0.0, 252) == pytest.approx(
        sharpe_ratio(benchmark.returns, 0.0, 252), abs=1e-4
    )
    assert robustness.break_even_cost(benchmark, busy) == 0
    assert robustness.break_even_cost(result_of(base + 0.0004), benchmark) == float("inf")


def test_sensitivity_matches_a_direct_backtest_over_the_same_dates(random_returns):
    data = make_dataset(random_returns)
    table = robustness.sensitivity(data, ["hrp"], lookbacks=(40, 80), rebalances=(5, 10))
    options = {"lookback": 40, "rebalance_every": 10, "start": 80}
    hrp, equal = (walk_forward(data, make_strategy(n), **options) for n in ("hrp", "equal-weight"))
    assert len(hrp.returns) == len(random_returns) - 80
    expected = hrp.summary()["sharpe"] - equal.summary()["sharpe"]
    assert table.loc[(40, 10), "hrp"] == pytest.approx(expected)


def test_by_period_splits_on_calendar_blocks(multi):
    result = walk_forward(multi, make_strategy("equal-weight"))
    table = robustness.by_period({"equal-weight": result})
    part = result.returns.loc["1990":"1999"]
    expected = sharpe_ratio(part, result.risk_free.loc[part.index], 12)
    assert table.loc["1990-1999", "equal-weight"] == pytest.approx(expected)


def test_experiment_scores_are_shares_of_the_true_best():
    table = experiment.estimation_error(assets=(4,), months=60, trials=15, seed=1)
    assert table["share_of_best"].max() <= 1 + 1e-9
    fitted = table.set_index("strategy").loc["max-sharpe"]
    assert fitted["seeming_sharpe"] > fitted["true_sharpe"]


def test_experiment_approaches_the_truth_with_endless_history():
    short, long = (
        experiment.estimation_error(
            assets=(3,), months=m, trials=10, names=["max-sharpe"], cov="sample"
        )["share_of_best"].iloc[0]
        for m in (60, 200_000)
    )
    assert long > 0.99 > short


def test_random_market_is_a_valid_covariance():
    _, cov = experiment.random_market(50, np.random.default_rng(0))
    assert np.linalg.eigvalsh(cov).min() > 0
