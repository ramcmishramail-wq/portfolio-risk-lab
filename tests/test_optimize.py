import itertools

import numpy as np
import pandas as pd
import pytest

from risklab import covariance
from risklab.metrics import expected_shortfall
from risklab.optimize import (
    STRATEGIES,
    Bounds,
    OptimizationError,
    efficient_frontier,
    fixed_strategy,
    hierarchical_risk_parity,
    make_strategy,
    max_sharpe,
    min_cvar,
    min_variance,
    risk_contributions,
    risk_parity,
)


def grid(n=3, steps=50):
    for combo in itertools.product(range(steps + 1), repeat=n - 1):
        if sum(combo) <= steps:
            yield np.array([*combo, steps - sum(combo)]) / steps


def diagonal(*variances):
    names = list("ABCDEFGH"[: len(variances)])
    return pd.DataFrame(np.diag(variances), index=names, columns=names)


@pytest.mark.parametrize("name", STRATEGIES)
@pytest.mark.parametrize("cov", covariance.ESTIMATORS)
def test_every_strategy_gives_valid_weights(name, cov, random_returns):
    weights = make_strategy(name, cov=cov)(random_returns, 0.0)
    assert weights.sum() == pytest.approx(1)
    assert (weights >= 0).all()
    assert list(weights.index) == list(random_returns.columns)


def test_min_variance_with_uncorrelated_assets_is_inverse_variance():
    weights = min_variance(diagonal(0.01, 0.02, 0.04))
    assert weights.tolist() == pytest.approx([4 / 7, 2 / 7, 1 / 7], abs=1e-5)


def test_optimisers_beat_every_portfolio_on_a_grid(random_returns):
    r = random_returns[["A", "B", "C"]]
    mean, cov = r.mean(), r.cov()
    candidates = list(grid())
    c, m = cov.to_numpy(), mean.to_numpy()
    w = min_variance(cov).to_numpy()
    assert w @ c @ w <= min(g @ c @ g for g in candidates) * (1 + 1e-6)
    w = max_sharpe(mean, cov, 0.0001).to_numpy()
    best = max((m @ g - 0.0001) / np.sqrt(g @ c @ g) for g in candidates)
    assert (m @ w - 0.0001) / np.sqrt(w @ c @ w) >= best * (1 - 1e-6)
    w = min_cvar(r)
    best = min(expected_shortfall(pd.Series(r.to_numpy() @ g)) for g in candidates)
    assert expected_shortfall(r @ w) <= best * (1 + 1e-6)


def test_bounded_max_sharpe_beats_the_allowed_grid(random_returns):
    r = random_returns[["A", "B", "C"]]
    m, c = r.mean().to_numpy(), r.cov().to_numpy()
    bounds = Bounds(0.1, 0.5)
    w = max_sharpe(r.mean(), r.cov(), 0.0, bounds)
    assert w.between(0.1 - 1e-6, 0.5 + 1e-6).all()
    allowed = [g for g in grid() if g.min() >= 0.1 and g.max() <= 0.5]
    best = max(m @ g / np.sqrt(g @ c @ g) for g in allowed)
    assert m @ w.to_numpy() / np.sqrt(w @ c @ w) >= best * (1 - 1e-6)


def test_risk_parity_equalises_or_follows_the_budget(random_returns):
    cov = random_returns.cov()
    assert risk_contributions(risk_parity(cov), cov).tolist() == pytest.approx([0.2] * 5)
    budget = pd.Series([0.4, 0.3, 0.1, 0.1, 0.1], index=cov.index)
    shares = risk_contributions(risk_parity(cov, budget), cov)
    assert shares.tolist() == pytest.approx(budget.tolist())


def test_results_do_not_depend_on_return_units(random_returns):
    cov = random_returns.cov()
    for optimiser in (min_variance, risk_parity, hierarchical_risk_parity):
        small, large = optimiser(cov), optimiser(cov * 1e4)
        assert small.tolist() == pytest.approx(large.tolist(), abs=1e-5)


def test_hrp_with_two_uncorrelated_assets_is_inverse_variance():
    assert hierarchical_risk_parity(diagonal(0.01, 0.03)).tolist() == pytest.approx([0.75, 0.25])


def test_hrp_handles_duplicate_assets():
    r = pd.DataFrame({"A": [0.01, -0.02, 0.03, 0.0], "C": [0.02, 0.01, -0.01, 0.03]})
    r["B"] = r["A"]
    weights = hierarchical_risk_parity(r.cov())
    assert weights.sum() == pytest.approx(1) and np.isfinite(weights).all()


def test_frontier_rises_and_ends_at_the_best_asset(random_returns):
    mean = random_returns.mean()
    frontier = efficient_frontier(mean, random_returns.cov(), points=10)
    assert (np.diff(frontier["return"]) > 0).all()
    assert (np.diff(frontier["volatility"]) > -1e-9).all()
    assert frontier["return"].iloc[-1] == pytest.approx(mean.max(), rel=1e-4)


def test_limits_that_cannot_work_are_refused():
    cov = diagonal(1, 1, 1)
    with pytest.raises(OptimizationError, match="No portfolio of 3 assets"):
        min_variance(cov, Bounds(upper=0.3))
    with pytest.raises(OptimizationError, match="risk-free"):
        max_sharpe(pd.Series(-0.01, index=cov.index), cov)
    with pytest.raises(ValueError, match="cannot use weight limits"):
        make_strategy("hrp", bounds=Bounds(upper=0.5))


def test_max_sharpe_falls_back_when_nothing_beats_cash(random_returns):
    falling = random_returns - 0.05
    weights = make_strategy("max-sharpe", cov="sample")(falling, 0.0)
    assert weights.tolist() == pytest.approx(min_variance(falling.cov()).tolist())


def test_ledoit_wolf_matches_scikit_learn():
    # Reference values from sklearn.covariance.LedoitWolf().fit(x), version 1.10.0.
    x = np.random.default_rng(3).normal(size=(40, 4)) * [1.0, 2.0, 0.5, 1.5]
    matrix, shrinkage = covariance._ledoit_wolf(x)
    assert shrinkage == pytest.approx(0.20314785606783073, rel=1e-9)
    assert matrix[0, 1] == pytest.approx(-0.376999464472902, rel=1e-9)


def test_ewma_with_a_long_half_life_is_the_sample_covariance(random_returns):
    close = covariance.ewma(random_returns, half_life=1e9)
    np.testing.assert_allclose(close, random_returns.cov(), rtol=1e-5)


@pytest.mark.parametrize("edge", [1e-9, 1e-6, 1e-3])
@pytest.mark.parametrize("bounds", [Bounds(), Bounds(upper=0.4)])
def test_max_sharpe_survives_a_tiny_edge_over_cash(edge, bounds, random_returns):
    # Regression: the general solver used to fail when no asset clearly beat cash.
    cov = random_returns.cov()
    mean = pd.Series([edge, -0.01, 0.9 * edge, 0.8 * edge, -0.02], index=cov.index)
    weights = max_sharpe(mean, cov, 0.0, bounds)
    assert weights.sum() == pytest.approx(1) and mean @ weights > 0
    if not bounds.active:
        assert weights[["B", "E"]].max() < 0.05


def test_singular_covariance_falls_back_to_the_general_solver():
    names = ["A", "B"]
    cov = pd.DataFrame(0.04, index=names, columns=names)
    assert min_variance(cov).sum() == pytest.approx(1)


def test_fixed_strategy_fills_gaps_and_refuses_bad_weights(random_returns):
    weights = fixed_strategy({"B": 0.7, "A": 0.3})(random_returns, 0.0)
    assert weights.tolist() == [0.3, 0.7, 0, 0, 0]
    for bad in ({"A": 0.5}, {"A": 1.5, "B": -0.5}, {}):
        with pytest.raises(ValueError):
            fixed_strategy(bad)
