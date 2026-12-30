import numpy as np
import pandas as pd
import pytest

from risklab import stress
from risklab.optimize import equal_weight
from risklab.simulate import project


def test_replay_contributions_add_up(multi):
    weights = equal_weight(multi.prices.columns)
    table = stress.replay(multi, weights)
    assert set(table.index) == set(multi.episodes)
    assets = table[list(weights.index)].astype(float)
    np.testing.assert_allclose(assets.sum(axis=1), table["portfolio"])


def test_worst_window_by_hand():
    r = pd.Series([0.1, -0.2, -0.1, 0.3], index=pd.bdate_range("2024-01-01", periods=4))
    table = stress.worst_windows(r, (1, 2, 9))
    assert table["return"].tolist() == pytest.approx([-0.2, 0.8 * 0.9 - 1])
    assert table["first"][1] == r.index[1] and table["last"][1] == r.index[2]


def test_shock_moves_other_assets_by_their_beta():
    names = ["A", "B"]
    cov = pd.DataFrame([[0.04, 0.01], [0.01, 0.09]], index=names, columns=names)
    table = stress.shock(pd.Series([0.6, 0.4], index=names), cov, {"A": -0.2})
    assert table["move"].tolist() == pytest.approx([-0.2, -0.05])
    assert table["contribution"].sum() == pytest.approx(-0.14)
    with pytest.raises(ValueError, match="Unknown asset"):
        stress.shock(pd.Series([1.0], index=["A"]), cov, {"Z": 0.1})


def test_projection_with_constant_returns_is_exact():
    result = project(pd.Series([0.01] * 50), periods=12, start=100, contribution=10, paths=20)
    expected = 100 * 1.01**12 + 10 * (1.01**12 - 1) / 0.01
    np.testing.assert_allclose(result.values[:, -1], expected)
    assert result.paid_in[-1] == 220
    assert result.chance_of(expected - 1) == 1 and result.chance_of(expected + 1) == 0


def test_projection_ruin_is_permanent_and_seeded():
    r = pd.Series(np.random.default_rng(0).normal(0.0, 0.05, 300))
    a = project(r, periods=60, start=100, contribution=-3, paths=500, seed=4)
    b = project(r, periods=60, start=100, contribution=-3, paths=500, seed=4)
    np.testing.assert_array_equal(a.values, b.values)
    assert 0 < a.chance_of_ruin <= 1
    broke = (a.values[:, 1:] == 0).any(axis=1)
    assert (a.values[broke, -1] == 0).all() and broke.mean() == a.chance_of_ruin
