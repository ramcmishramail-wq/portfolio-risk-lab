"""An experiment with known answers: how much does estimation error cost?

On real data nobody knows the true best portfolio. Here the true returns and
covariances are set by us, each strategy sees only a sample of simulated history,
and its weights are then scored against the truth.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from risklab.optimize import STRATEGIES, make_strategy, max_sharpe

MONTHS = 12


def random_market(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """True monthly excess returns and covariance of `n` stock-like assets.

    One market factor (15% volatility, 5% a year premium) with betas around 1, plus
    independent noise of 10% to 30% a year. Each asset also has its own small
    alpha (1% standard deviation), so a better portfolio than the market exists.
    """
    beta = rng.uniform(0.5, 1.5, n)
    own = rng.uniform(0.10, 0.30, n)
    alpha = rng.normal(0, 0.01, n)
    mean = (0.05 * beta + alpha) / MONTHS
    cov = (0.15**2 * np.outer(beta, beta) + np.diag(own**2)) / MONTHS
    return mean, cov


def estimation_error(
    *,
    assets: Sequence[int] = (5, 20, 50),
    months: int = 120,
    trials: int = 100,
    names: Sequence[str] = tuple(STRATEGIES),
    cov: str = "ledoit-wolf",
    seed: int = 0,
) -> pd.DataFrame:
    """True Sharpe ratio each strategy achieves, as a share of the best possible.

    1.0 would mean the weights are perfect. Returns one row per strategy and
    number of assets, with the average share, its standard error, and the average
    Sharpe ratio the strategy *seemed* to have on the history it was fitted to.
    """
    if months < 12 or trials < 2 or min(assets) < 2:
        raise ValueError("Use at least 12 months, 2 trials and 2 assets.")
    rng = np.random.default_rng(seed)
    year = np.sqrt(MONTHS)
    rows = []
    for n in assets:
        columns = pd.Index([f"A{i + 1}" for i in range(n)])
        share = {name: np.empty(trials) for name in names}
        seemed = {name: np.empty(trials) for name in names}
        true = {name: np.empty(trials) for name in names}
        for trial in range(trials):
            mean, matrix = random_market(n, rng)
            truth = pd.DataFrame(matrix, index=columns, columns=columns)
            ideal = max_sharpe(pd.Series(mean, index=columns), truth).to_numpy()
            best = mean @ ideal / np.sqrt(ideal @ matrix @ ideal)
            history = pd.DataFrame(
                rng.multivariate_normal(mean, matrix, size=months, method="cholesky"),
                columns=columns,
            )
            for name in names:
                w = make_strategy(name, cov=cov)(history, 0.0).to_numpy()
                achieved = mean @ w / np.sqrt(w @ matrix @ w)
                fitted = history.to_numpy() @ w
                share[name][trial] = achieved / best
                true[name][trial] = achieved * year
                seemed[name][trial] = fitted.mean() / fitted.std(ddof=1) * year
        for name in names:
            rows.append(
                {
                    "strategy": name,
                    "assets": n,
                    "share_of_best": share[name].mean(),
                    "standard_error": share[name].std(ddof=1) / np.sqrt(trials),
                    "true_sharpe": true[name].mean(),
                    "seeming_sharpe": seemed[name].mean(),
                }
            )
    return pd.DataFrame(rows)
