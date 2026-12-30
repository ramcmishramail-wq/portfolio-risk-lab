import numpy as np
import pandas as pd
import pytest

from risklab.backtest import walk_forward
from risklab.optimize import STRATEGIES, make_strategy
from tests.conftest import make_dataset


def fixed(*weights):
    return lambda history, risk_free: pd.Series(weights, index=history.columns)


@pytest.fixture
def tiny():
    index = pd.bdate_range("2024-01-01", periods=5)
    returns = pd.DataFrame(
        {"A": [0.0, 0.0, 0.10, 0.10, 0.0], "B": [0.0, 0.0, 0.0, -0.10, 0.0]}, index=index
    )
    return make_dataset(returns, lookback=2, rebalance_every=2)


def test_drift_turnover_and_costs_by_hand(tiny):
    result = walk_forward(tiny, fixed(0.5, 0.5), cost_bps=100)
    # Day 1: half of the money earns 10%. Weights drift to 55/105 and 50/105.
    # Day 2: no trade, so the drifted weights earn +10% and -10%.
    day_two = (55 * 0.10 - 50 * 0.10) / 105
    assert result.gross_returns.tolist() == pytest.approx([0.05, day_two, 0.0])
    # Before the second rebalance the holdings are 60.5 and 45 out of 105.5.
    traded = abs(0.5 - 60.5 / 105.5) + abs(0.5 - 45 / 105.5)
    assert result.turnover.tolist() == pytest.approx([1.0, traded])
    assert result.returns.iloc[0] == pytest.approx(0.99 * 1.05 - 1)
    assert result.returns.iloc[2] == pytest.approx(-traded * 0.01)


@pytest.mark.parametrize("name", STRATEGIES)
def test_changing_the_future_never_changes_the_past(name, random_returns):
    cut = 300
    changed = random_returns.copy()
    changed.iloc[cut:] = changed.iloc[cut:].to_numpy()[::-1] * 3
    strategy = make_strategy(name)
    first = walk_forward(make_dataset(random_returns), strategy)
    second = walk_forward(make_dataset(changed), strategy)
    before = first.returns.index < random_returns.index[cut]
    np.testing.assert_allclose(first.returns[before], second.returns[before], atol=1e-10)
    # The weights that apply from the cut date itself also use earlier data only.
    dates = first.weights.index <= random_returns.index[cut]
    np.testing.assert_allclose(first.weights[dates], second.weights[dates], atol=1e-7)
    assert not np.allclose(first.returns[~before], second.returns[~before])


def test_strategy_sees_exactly_the_lookback_window(tiny):
    seen = []

    def spy(history, risk_free):
        seen.append((history.index[0], history.index[-1], len(history)))
        return pd.Series([1.0, 0.0], index=history.columns)

    walk_forward(tiny, spy)
    index = tiny.returns.index
    assert seen == [(index[0], index[1], 2), (index[2], index[3], 2)]


def test_costs_only_ever_hurt(multi):
    strategy = make_strategy("max-sharpe")
    free = walk_forward(multi, strategy, cost_bps=0)
    paid = walk_forward(multi, strategy, cost_bps=50)
    assert (paid.returns <= free.returns + 1e-15).all()
    pd.testing.assert_series_equal(free.returns, free.gross_returns, check_names=False)


def test_bad_settings_are_refused(tiny):
    with pytest.raises(ValueError, match="needs more"):
        walk_forward(tiny, fixed(0.5, 0.5), lookback=10)
    with pytest.raises(ValueError, match="invalid weights"):
        walk_forward(tiny, fixed(0.5, 0.6))
    with pytest.raises(ValueError, match="negative"):
        walk_forward(tiny, fixed(0.5, 0.5), cost_bps=-1)
