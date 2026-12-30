import numpy as np
import pandas as pd
import pytest

from risklab import metrics


def series(values):
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values), freq="MS"))


def test_annual_return_compounds():
    assert metrics.annual_return(series([0.01] * 24), 12) == pytest.approx(1.01**12 - 1)


def test_sharpe_by_hand():
    r = series([0.02, 0.00, 0.04, -0.02])
    excess = np.array([0.01, -0.01, 0.03, -0.03])
    expected = excess.mean() / excess.std(ddof=1) * np.sqrt(12)
    assert metrics.sharpe_ratio(r, 0.01, 12) == pytest.approx(expected)
    assert np.isnan(metrics.sharpe_ratio(series([0.01] * 5), 0.0, 12))


def test_first_period_loss_counts_as_drawdown():
    assert metrics.drawdown(series([-0.10, 0.05])).iloc[0] == pytest.approx(-0.10)


def test_drawdown_table_separates_episodes():
    table = metrics.drawdown_table(series([0.10, -0.10, 0.20, -0.50, 0.10]))
    assert table["depth"].tolist() == pytest.approx([-0.5, -0.1])
    assert pd.isna(table["recovery"][0])  # still under water at the end
    assert table["peak"][1] == pd.Timestamp("2020-01-01")
    assert table["recovery"][1] == pd.Timestamp("2020-03-01")


def test_expected_shortfall_by_hand():
    r = series([-0.10, -0.06, -0.02, *[0.01] * 17])
    # 5% of 20 periods is one; 7.5% is one and a half.
    assert metrics.expected_shortfall(r, 0.95) == pytest.approx(0.10)
    assert metrics.expected_shortfall(r, 0.925) == pytest.approx((0.10 + 0.5 * 0.06) / 1.5)


def test_expected_shortfall_is_never_below_var(random_returns):
    for column in random_returns:
        r = random_returns[column]
        assert metrics.expected_shortfall(r) >= metrics.value_at_risk(r)


def test_bootstrap_blocks_run_in_order_with_the_right_length():
    rng = np.random.default_rng(0)
    draws = metrics.stationary_bootstrap_indices(500, 400, 10, rng, paths=200)
    assert draws.shape == (200, 400) and draws.min() >= 0 and draws.max() < 500
    follows = (draws[:, 1:] == (draws[:, :-1] + 1) % 500).mean()
    assert follows == pytest.approx(0.9, abs=0.01)


def test_sharpe_difference_detects_a_real_gap_and_ignores_none():
    rng = np.random.default_rng(1)
    common, noise = rng.normal(0, 0.01, (2, 1500))
    a, b = pd.Series(common + 0.001), pd.Series(common + noise * 0.1)
    _, low, _ = metrics.sharpe_difference(a, b, 0.0, 252)
    assert low > 0
    gap, low, high = metrics.sharpe_difference(b, b, 0.0, 252)
    assert gap == low == high == 0


def test_after_inflation_by_hand(multi):
    r = series([0.10, 0.02])
    real = metrics.after_inflation(r, pd.Series([0.05, 0.02], index=r.index))
    assert real.tolist() == pytest.approx([1.10 / 1.05 - 1, 0.0])
    # US consumer prices rose about 13% over 1980, the well-known peak year.
    assert (1 + multi.inflation.loc["1980"]).prod() - 1 == pytest.approx(0.125, abs=0.01)
