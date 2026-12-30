"""Long-only, fully invested portfolio construction.

Every optimiser returns weights as a Series that sums to one. `make_strategy`
wraps them as functions of past returns, which is what the backtester needs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.linalg import solve_triangular
from scipy.optimize import linprog, minimize, nnls
from scipy.spatial.distance import squareform

from risklab.covariance import ESTIMATORS, correlation

# (past returns, risk-free return per period) -> target weights
Strategy = Callable[[pd.DataFrame, float], pd.Series]


class OptimizationError(RuntimeError):
    """The optimiser could not find a valid portfolio."""


@dataclass(frozen=True)
class Bounds:
    """The smallest and largest weight allowed for any single asset."""

    lower: float = 0.0
    upper: float = 1.0

    def check(self, n: int) -> None:
        if not 0 <= self.lower <= self.upper <= 1:
            raise OptimizationError("Weight limits must satisfy 0 <= minimum <= maximum <= 1.")
        if self.lower * n > 1 + 1e-12 or self.upper * n < 1 - 1e-12:
            raise OptimizationError(
                f"No portfolio of {n} assets can add up to 100% with every weight "
                f"between {self.lower:.1%} and {self.upper:.1%}."
            )

    @property
    def active(self) -> bool:
        return self.lower > 0 or self.upper < 1


FREE = Bounds()


def _finish(weights: np.ndarray, names: pd.Index, bounds: Bounds) -> pd.Series:
    """Remove solver rounding noise, then confirm the limits really hold."""
    clean = np.clip(weights, bounds.lower, bounds.upper)
    clean[clean < 1e-8] = 0.0
    clean = clean / clean.sum()
    if clean.min() < bounds.lower - 1e-6 or clean.max() > bounds.upper + 1e-6:
        raise OptimizationError("The solver returned weights outside the limits.")
    return pd.Series(clean, index=names, name="weight")


def equal_weight(names: pd.Index) -> pd.Series:
    return pd.Series(1 / len(names), index=names, name="weight")


def inverse_volatility(cov: pd.DataFrame) -> pd.Series:
    inverse = 1 / np.sqrt(np.diag(cov))
    return _finish(inverse / inverse.sum(), cov.index, FREE)


def _quadratic(
    cov: np.ndarray, bounds: Bounds, mean: np.ndarray | None = None, target: float | None = None
) -> np.ndarray:
    """Lowest variance, optionally with a required expected return."""
    n = len(cov)
    scale = np.trace(cov) / n  # keeps the objective near 1 whatever the data frequency
    q = cov / scale
    constraints: list[dict] = [
        {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}
    ]
    if mean is not None and target is not None:
        unit = max(float(np.ptp(mean)), 1e-12)
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: (mean @ w - target) / unit,
                "jac": lambda w: mean / unit,
            }
        )
    result = minimize(
        lambda w: 0.5 * w @ q @ w,
        np.full(n, 1 / n),
        jac=lambda w: q @ w,
        bounds=[(bounds.lower, bounds.upper)] * n,
        constraints=constraints,
        method="SLSQP",
        options={"maxiter": 1000, "ftol": 1e-13},
    )
    if not result.success:
        raise OptimizationError(f"Minimum-variance solver failed: {result.message}")
    return result.x


def _exact_ratio(cov: np.ndarray, reward: np.ndarray, bounds: Bounds) -> np.ndarray | None:
    """Exact weights with the highest reward per unit of volatility within the limits.

    The weights are proportional to the y that minimises 0.5 y'Cy - reward'y with
    Ry >= 0, where each row of R states one weight limit in a form that does not
    depend on the size of y. Both routes below end in non-negative least squares,
    which needs no starting point or step size. With a reward of one for every
    asset this is the minimum-variance portfolio. Gives None if C is singular, so
    the caller can use a general solver.
    """
    n = len(cov)
    try:
        root = np.linalg.cholesky(cov / (np.trace(cov) / n))
    except np.linalg.LinAlgError:
        return None
    aim = solve_triangular(root, reward / np.abs(reward).max(), lower=True)
    if not bounds.active:
        # Only y >= 0 is needed, so solve for y directly. The dual below would lose
        # precision when every reward is close to zero.
        y, _ = nnls(root.T, aim)
        return y / y.sum() if y.sum() > 0 else None
    limits = np.vstack([np.eye(n) - bounds.lower, bounds.upper - np.eye(n)])
    pull = solve_triangular(root, limits.T, lower=True)
    # y = C^-1 (reward + R' price), where price >= 0 is the cost of each limit.
    price, _ = nnls(pull, -aim)
    y = solve_triangular(root.T, aim + pull @ price, lower=False)
    return y / y.sum() if y.sum() > 0 else None


def min_variance(cov: pd.DataFrame, bounds: Bounds = FREE) -> pd.Series:
    bounds.check(len(cov))
    exact = _exact_ratio(cov.to_numpy(), np.ones(len(cov)), bounds)
    if exact is not None:
        return _finish(exact, cov.index, bounds)
    return _finish(_quadratic(cov.to_numpy(), bounds), cov.index, bounds)


def max_sharpe(
    mean: pd.Series, cov: pd.DataFrame, risk_free: float = 0.0, bounds: Bounds = FREE
) -> pd.Series:
    """Highest expected excess return per unit of volatility.

    The ratio is not convex, so this solves the equivalent convex problem:
    minimise y'Cy with (mean - risk_free)'y = 1, then rescale y to sum to one.
    """
    n = len(cov)
    bounds.check(n)
    excess = mean.to_numpy() - risk_free
    if _best_return(excess, bounds) <= 0:
        raise OptimizationError("No allowed portfolio is expected to beat the risk-free rate.")
    exact = _exact_ratio(cov.to_numpy(), excess, bounds)
    if exact is not None:
        return _finish(exact, cov.index, bounds)
    # In units of the best allowed return, y stays near 1 even when the edge is tiny.
    e = excess / _best_return(excess, bounds)
    q = cov.to_numpy() / (np.trace(cov.to_numpy()) / n)
    constraints: list[dict] = [{"type": "eq", "fun": lambda y: e @ y - 1, "jac": lambda y: e}]
    if bounds.active:
        # rows @ y >= 0 enforces the weight limits
        rows = np.vstack([np.eye(n) - bounds.lower, bounds.upper - np.eye(n)])
        constraints.append({"type": "ineq", "fun": lambda y: rows @ y, "jac": lambda y: rows})
    start = _best_weights(excess, bounds)
    result = minimize(
        lambda y: 0.5 * y @ q @ y,
        start / (e @ start),
        jac=lambda y: q @ y,
        bounds=[(0, None)] * n,
        constraints=constraints,
        method="SLSQP",
        options={"maxiter": 1000, "ftol": 1e-13},
    )
    if not result.success or result.x.sum() <= 0:
        raise OptimizationError(f"Maximum-Sharpe solver failed: {result.message}")
    return _finish(result.x / result.x.sum(), cov.index, bounds)


def _best_weights(values: np.ndarray, bounds: Bounds) -> np.ndarray:
    """Weights within the limits that maximise values @ w (a greedy fill)."""
    n = len(values)
    weights = np.full(n, bounds.lower)
    left = 1 - weights.sum()
    for i in np.argsort(-values, kind="stable"):
        add = min(bounds.upper - bounds.lower, left)
        weights[i] += add
        left -= add
    return weights


def _best_return(values: np.ndarray, bounds: Bounds) -> float:
    return float(values @ _best_weights(values, bounds))


def risk_parity(cov: pd.DataFrame, budget: pd.Series | None = None) -> pd.Series:
    """Weights whose shares of portfolio variance match `budget` (equal by default).

    Solves Spinu's convex form, 0.5 x'Cx - sum(b ln x), one coordinate at a time.
    """
    c = cov.to_numpy()
    n = len(c)
    b = np.full(n, 1 / n) if budget is None else budget.reindex(cov.index).to_numpy(dtype=float)
    if not np.isfinite(b).all() or (b <= 0).any():
        raise OptimizationError("Every asset needs a positive risk budget.")
    b = b / b.sum()
    c = c / (np.trace(c) / n)
    x = np.sqrt(b / np.diag(c))
    for _ in range(10_000):
        for i in range(n):
            others = c[i] @ x - c[i, i] * x[i]
            x[i] = (-others + np.sqrt(others**2 + 4 * c[i, i] * b[i])) / (2 * c[i, i])
        share = x * (c @ x)
        if np.abs(share / share.sum() - b).max() < 1e-10:
            return _finish(x / x.sum(), cov.index, FREE)
    raise OptimizationError("Risk parity did not converge.")


def hierarchical_risk_parity(cov: pd.DataFrame) -> pd.Series:
    """Lopez de Prado (2016): cluster by correlation, then split risk down the tree.

    It never inverts the covariance matrix, so it stays stable when assets are
    nearly redundant.
    """
    n = len(cov)
    if n == 1:
        return equal_weight(cov.index)
    c = cov.to_numpy()
    distance = np.sqrt((1 - correlation(cov).to_numpy()) / 2)
    # Assets are compared by their whole pattern of distances to the others.
    pattern = np.sqrt(((distance[:, None, :] - distance[None, :, :]) ** 2).sum(axis=2))
    order = leaves_list(linkage(squareform(pattern, checks=False), method="single"))
    weights = np.ones(n)
    stack = [order]
    while stack:
        group = stack.pop()
        if len(group) < 2:
            continue
        left, right = np.split(group, [len(group) // 2])
        risk_left, risk_right = _cluster_variance(c, left), _cluster_variance(c, right)
        share = risk_right / (risk_left + risk_right)
        weights[left] *= share
        weights[right] *= 1 - share
        stack += [left, right]
    return _finish(weights / weights.sum(), cov.index, FREE)


def _cluster_variance(c: np.ndarray, members: np.ndarray) -> float:
    block = c[np.ix_(members, members)]
    w = 1 / np.diag(block)
    w /= w.sum()
    return float(w @ block @ w)


def min_cvar(returns: pd.DataFrame, level: float = 0.95, bounds: Bounds = FREE) -> pd.Series:
    """Lowest expected shortfall over the given periods.

    Rockafellar and Uryasev (2000) turn this into a linear programme with one
    extra variable per period for the loss beyond VaR.
    """
    x = returns.to_numpy()
    t, n = x.shape
    bounds.check(n)
    scale = x.std() or 1.0
    x = x / scale
    cost = np.concatenate([np.zeros(n), [1.0], np.full(t, 1 / ((1 - level) * t))])
    result = linprog(
        cost,
        A_ub=np.hstack([-x, -np.ones((t, 1)), -np.eye(t)]),
        b_ub=np.zeros(t),
        A_eq=np.concatenate([np.ones(n), np.zeros(t + 1)])[None, :],
        b_eq=[1.0],
        bounds=[(bounds.lower, bounds.upper)] * n + [(None, None)] + [(0, None)] * t,
        method="highs",
    )
    if not result.success:
        raise OptimizationError(f"Minimum-CVaR solver failed: {result.message}")
    return _finish(result.x[:n], returns.columns, bounds)


def efficient_frontier(
    mean: pd.Series, cov: pd.DataFrame, points: int = 25, bounds: Bounds = FREE
) -> pd.DataFrame:
    """Lowest-variance portfolios from the minimum-variance return up to the highest return.

    Columns: `return` and `volatility` per period, then one weight per asset.
    """
    m, c = mean.to_numpy(), cov.to_numpy()
    start = float(m @ min_variance(cov, bounds))
    rows = []
    for target in np.linspace(start, _best_return(m, bounds), points):
        # Easing the target by a hair keeps the last point feasible after rounding.
        slack = 1e-9 * max(abs(target), 1e-6)
        w = _finish(_quadratic(c, bounds, m, target - slack), cov.index, bounds).to_numpy()
        rows.append([m @ w, np.sqrt(w @ c @ w), *w])
    return pd.DataFrame(rows, columns=["return", "volatility", *cov.index])


def risk_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Each asset's share of portfolio variance. The shares sum to one."""
    w = weights.reindex(cov.index).to_numpy()
    part = w * (cov.to_numpy() @ w)
    return pd.Series(part / part.sum(), index=cov.index, name="risk_share")


STRATEGIES: dict[str, str] = {
    "equal-weight": "Equal weight",
    "inverse-vol": "Inverse volatility",
    "min-variance": "Minimum variance",
    "risk-parity": "Risk parity",
    "hrp": "Hierarchical risk parity",
    "max-sharpe": "Maximum Sharpe",
    "min-cvar": "Minimum CVaR",
}
CUSTOM = "custom"
CUSTOM_LABEL = "Your portfolio"
SUPPORTS_BOUNDS = frozenset({"min-variance", "max-sharpe", "min-cvar"})


def fixed_strategy(weights: Mapping[str, float]) -> Strategy:
    """Always return to the same weights, such as 60% stocks and 40% bonds.

    Assets that are not named get nothing. The weights must add up to 1.
    """
    values = pd.Series(weights, dtype=float)
    if values.empty or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Weights must be zero or more.")
    if abs(values.sum() - 1) > 1e-6:
        raise ValueError(f"The weights add up to {values.sum():.1%}, not 100%.")

    def strategy(history: pd.DataFrame, risk_free: float) -> pd.Series:
        unknown = values.index.difference(history.columns)
        if len(unknown):
            raise ValueError(
                f"Unknown asset: {', '.join(unknown)}. Known: {', '.join(history.columns)}."
            )
        return values.reindex(history.columns, fill_value=0.0).rename("weight")

    return strategy


def make_strategy(name: str, *, cov: str = "ledoit-wolf", bounds: Bounds = FREE) -> Strategy:
    """Build a named strategy from `STRATEGIES`.

    Limits apply to the three optimisers that can honour them. Asking for limits
    with any other strategy is an error, so they are never dropped silently.
    """
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy {name!r}. Choose from: {', '.join(STRATEGIES)}.")
    if cov not in ESTIMATORS:
        raise ValueError(f"Unknown covariance {cov!r}. Choose from: {', '.join(ESTIMATORS)}.")
    if bounds.active and name not in SUPPORTS_BOUNDS:
        raise ValueError(
            f"{name} cannot use weight limits. These can: {', '.join(sorted(SUPPORTS_BOUNDS))}."
        )
    estimate = ESTIMATORS[cov]

    def strategy(history: pd.DataFrame, risk_free: float) -> pd.Series:
        if name == "equal-weight":
            return equal_weight(history.columns)
        if name == "min-cvar":
            return min_cvar(history, bounds=bounds)
        matrix = estimate(history)
        if name == "inverse-vol":
            return inverse_volatility(matrix)
        if name == "risk-parity":
            return risk_parity(matrix)
        if name == "hrp":
            return hierarchical_risk_parity(matrix)
        if name == "min-variance":
            return min_variance(matrix, bounds)
        mean = history.mean()
        if _best_return(mean.to_numpy() - risk_free, bounds) <= 0:
            # Nothing beat the risk-free rate in this window, so the ratio has no
            # useful maximum. Fall back to the least risky portfolio.
            return min_variance(matrix, bounds)
        return max_sharpe(mean, matrix, risk_free, bounds)

    return strategy
