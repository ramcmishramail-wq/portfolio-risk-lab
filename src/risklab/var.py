"""One-period VaR and expected shortfall forecasts, and tests of whether they hold up.

Sign convention: VaR and ES are positive losses. A *breach* is a period whose
loss is larger than the VaR forecast made the period before.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln, xlogy

RISKMETRICS_DECAY = 0.94
GARCH_REFIT_EVERY = 63

# (all returns, first period to forecast, window, tail) -> VaR and ES arrays
Model = Callable[[np.ndarray, int, int, float], tuple[np.ndarray, np.ndarray]]


def _windows(x: np.ndarray, window: int, start: int) -> np.ndarray:
    """Row i holds the `window` values just before period start + i."""
    return np.lib.stride_tricks.sliding_window_view(x, window)[start - window : len(x) - window]


def _tail_mean(rows: np.ndarray, tail: float) -> np.ndarray:
    """Average loss over the worst `tail` share of each row."""
    size = rows.shape[1] * tail
    whole = int(np.floor(size + 1e-9))
    losses = -np.sort(rows, axis=1)[:, : whole + 1]
    weights = np.ones(losses.shape[1])
    weights[whole:] = max(size - whole, 0.0)
    return losses @ weights / size


def historical(
    x: np.ndarray, start: int, window: int, tail: float
) -> tuple[np.ndarray, np.ndarray]:
    rows = _windows(x, window, start)
    return -np.quantile(rows, tail, axis=1), _tail_mean(rows, tail)


def normal(x: np.ndarray, start: int, window: int, tail: float) -> tuple[np.ndarray, np.ndarray]:
    rows = _windows(x, window, start)
    mean, deviation = rows.mean(axis=1), rows.std(axis=1, ddof=1)
    z = stats.norm.ppf(tail)
    return -(mean + z * deviation), -mean + deviation * stats.norm.pdf(z) / tail


def cornish_fisher(
    x: np.ndarray, start: int, window: int, tail: float
) -> tuple[np.ndarray, np.ndarray]:
    """Normal quantiles adjusted for skew and fat tails. ES averages the tail quantiles."""
    rows = _windows(x, window, start)
    mean, deviation = rows.mean(axis=1), rows.std(axis=1, ddof=1)
    skew, kurt = stats.skew(rows, axis=1)[:, None], stats.kurtosis(rows, axis=1)[:, None]
    grid = (np.arange(200) + 0.5) / 200 * tail
    z = stats.norm.ppf(np.append(tail, grid))[None, :]
    adjusted = (
        z + (z**2 - 1) * skew / 6 + (z**3 - 3 * z) * kurt / 24 - (2 * z**3 - 5 * z) * skew**2 / 36
    )
    var = -(mean + deviation * adjusted[:, 0])
    # The expansion can fold back on itself far out in the tail; ES may not be below VaR.
    es = -(mean + deviation * np.minimum(adjusted[:, 1:], adjusted[:, :1]).mean(axis=1))
    return var, es


def ewma_volatility(x: np.ndarray, warmup: int, decay: float = RISKMETRICS_DECAY) -> np.ndarray:
    """Forecast volatility for every period, using only earlier returns.

    The first `warmup` squared returns set the starting level, so only forecasts
    from `warmup` onwards are free of look-ahead.
    """
    first = np.mean(x[:warmup] ** 2)
    # v[t] = decay * v[t-1] + (1 - decay) * x[t-1]^2
    shocks = np.concatenate([[first], (1 - decay) * x[:-1] ** 2])
    return np.sqrt(lfilter([1.0], [1.0, -decay], shocks))


def ewma_normal(
    x: np.ndarray, start: int, window: int, tail: float
) -> tuple[np.ndarray, np.ndarray]:
    """RiskMetrics: normal returns, zero mean, exponentially weighted volatility."""
    volatility = ewma_volatility(x, window)[start:]
    z = stats.norm.ppf(tail)
    return -z * volatility, volatility * stats.norm.pdf(z) / tail


def filtered_historical(
    x: np.ndarray, start: int, window: int, tail: float
) -> tuple[np.ndarray, np.ndarray]:
    """Past returns in units of their own volatility, rescaled to today's volatility.

    This keeps the real shape of the tail while reacting to calm and stormy markets.
    """
    volatility = ewma_volatility(x, window)
    rows = _windows(x / volatility, window, start)
    now = volatility[start:]
    return -np.quantile(rows, tail, axis=1) * now, _tail_mean(rows, tail) * now


@dataclass(frozen=True)
class Garch:
    """GARCH(1,1) with Student-t shocks: v[t] = omega + alpha * e[t-1]^2 + beta * v[t-1]."""

    mean: float
    omega: float
    alpha: float
    beta: float
    dof: float

    def variance(self, x: np.ndarray, first: float) -> np.ndarray:
        """Variance forecasts for periods 0..len(x). The last one is out of sample."""
        shocks = (x - self.mean) ** 2
        inputs = np.concatenate([[first], self.omega + self.alpha * shocks])
        return lfilter([1.0], [1.0, -self.beta], inputs)


def fit_garch(x: np.ndarray) -> Garch:
    """Maximum likelihood with the long-run variance fixed at its sample value.

    Fixing it ("variance targeting") leaves three parameters, which makes the fit
    much more stable on short windows.
    """
    mean, sample_variance = float(x.mean()), float(x.var())
    if sample_variance <= 0:
        raise ValueError("GARCH needs returns that vary.")
    z = (x - mean) / np.sqrt(sample_variance)
    squared = z**2

    def unpack(p: np.ndarray) -> tuple[float, float, float]:
        persistence = 0.9995 / (1 + np.exp(-p[0]))
        alpha = persistence / (1 + np.exp(-p[1]))
        dof = 2.1 + np.exp(np.clip(p[2], -10, 6))
        return alpha, persistence - alpha, dof

    def negative_log_likelihood(p: np.ndarray) -> float:
        alpha, beta, dof = unpack(p)
        inputs = np.concatenate([[1.0], (1 - alpha - beta) + alpha * squared[:-1]])
        v = lfilter([1.0], [1.0, -beta], inputs)
        constant = gammaln((dof + 1) / 2) - gammaln(dof / 2) - 0.5 * np.log(np.pi * (dof - 2))
        density = constant - 0.5 * np.log(v) - (dof + 1) / 2 * np.log1p(squared / (v * (dof - 2)))
        return -float(density.mean())

    best = min(
        (
            minimize(negative_log_likelihood, start, method="Nelder-Mead", options={"maxiter": 600})
            for start in ([3.5, -2.5, 1.5], [1.0, -1.0, 1.5])
        ),
        key=lambda result: result.fun,
    )
    alpha, beta, dof = unpack(best.x)
    return Garch(mean, (1 - alpha - beta) * sample_variance, alpha, beta, dof)


def garch_t(x: np.ndarray, start: int, window: int, tail: float) -> tuple[np.ndarray, np.ndarray]:
    """GARCH(1,1)-t, refitted every `GARCH_REFIT_EVERY` periods on the latest window."""
    var, es = np.empty(len(x) - start), np.empty(len(x) - start)
    for begin in range(start, len(x), GARCH_REFIT_EVERY):
        end = min(begin + GARCH_REFIT_EVERY, len(x))
        history = x[begin - window : begin]
        model = fit_garch(history)
        # Run the recursion through the held-out block; each value uses earlier returns only.
        path = model.variance(x[begin - window : end - 1], float(history.var()))[window:]
        q = stats.t.ppf(tail, model.dof)
        unit = np.sqrt((model.dof - 2) / model.dof)  # gives the t shocks variance one
        tail_mean = stats.t.pdf(q, model.dof) / tail * (model.dof + q**2) / (model.dof - 1)
        volatility = np.sqrt(path)
        var[begin - start : end - start] = -(model.mean + volatility * unit * q)
        es[begin - start : end - start] = -model.mean + volatility * unit * tail_mean
    return var, es


MODELS: dict[str, tuple[str, Model]] = {
    "historical": ("Historical", historical),
    "normal": ("Normal", normal),
    "cornish-fisher": ("Cornish-Fisher", cornish_fisher),
    "ewma": ("EWMA normal", ewma_normal),
    "filtered": ("Filtered historical", filtered_historical),
    "garch": ("GARCH-t", garch_t),
}


def forecast(returns: pd.Series, model: str, *, level: float = 0.99, window: int) -> pd.DataFrame:
    """Out-of-sample forecasts with columns `return`, `var`, `es` and `breach`.

    The row for a period uses only returns from before that period.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown VaR model {model!r}. Choose from: {', '.join(MODELS)}.")
    if not 0.5 < level < 1:
        raise ValueError("level must be between 0.5 and 1, for example 0.99.")
    if window < 20 or len(returns) <= window:
        raise ValueError(
            f"The window must be at least 20 and shorter than the data ({len(returns)} periods)."
        )
    x = returns.to_numpy(dtype=float)
    var, es = MODELS[model][1](x, window, window, 1 - level)
    actual = x[window:]
    return pd.DataFrame(
        {"return": actual, "var": var, "es": es, "breach": -actual > var},
        index=returns.index[window:],
    )


# --- Tests of the forecasts -------------------------------------------------


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest class

    statistic: float
    p_value: float


def kupiec(breaches: np.ndarray, tail: float) -> TestResult:
    """Is the number of breaches consistent with the promised rate? (Kupiec 1995)"""
    n, k = len(breaches), int(np.sum(breaches))
    rate = k / n
    log_null = xlogy(k, tail) + xlogy(n - k, 1 - tail)
    log_seen = xlogy(k, rate) + xlogy(n - k, 1 - rate)
    statistic = max(0.0, float(-2 * (log_null - log_seen)))
    return TestResult(statistic, float(stats.chi2.sf(statistic, 1)))


def christoffersen(breaches: np.ndarray) -> TestResult:
    """Do breaches cluster, or is each independent of the one before? (Christoffersen 1998)"""
    before, after = np.asarray(breaches[:-1], bool), np.asarray(breaches[1:], bool)
    n00, n01 = np.sum(~before & ~after), np.sum(~before & after)
    n10, n11 = np.sum(before & ~after), np.sum(before & after)
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(len(before), 1)
    log_null = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    log_seen = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    statistic = max(0.0, float(-2 * (log_null - log_seen)))
    return TestResult(statistic, float(stats.chi2.sf(statistic, 1)))


def conditional_coverage(breaches: np.ndarray, tail: float) -> TestResult:
    """The two tests above combined: right number of breaches, and not clustered."""
    statistic = kupiec(breaches, tail).statistic + christoffersen(breaches).statistic
    return TestResult(statistic, float(stats.chi2.sf(statistic, 2)))


def acerbi_szekely(
    returns: np.ndarray, var: np.ndarray, es: np.ndarray, tail: float
) -> tuple[float, bool]:
    """Acerbi and Szekely (2014) second test of expected shortfall.

    Zero is expected from a correct model and negative values mean tail losses
    were larger than forecast. The authors find -0.70 to be a nearly
    distribution-free 5% critical value; it was derived for a 97.5% level and 250
    periods, so treat `passed` as a rule of thumb elsewhere.
    """
    breach = -returns > var
    statistic = float(np.sum(returns * breach / es) / (len(returns) * tail) + 1)
    return statistic, statistic > -0.70


def quantile_losses(returns: np.ndarray, var: np.ndarray, tail: float) -> np.ndarray:
    """Pinball loss of each forecast. Lower is better, and only the true VaR minimises it."""
    error = returns + var
    return np.where(error < 0, (tail - 1) * error, tail * error)


def quantile_loss(returns: np.ndarray, var: np.ndarray, tail: float) -> float:
    """Average of `quantile_losses`."""
    return float(np.mean(quantile_losses(returns, var, tail)))


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray) -> TestResult:
    """Is model A's average loss different from model B's? (Diebold and Mariano 1995)

    A negative statistic favours A. The standard error is Newey-West, because
    volatility clustering makes loss differences correlated over time.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    centred = d - d.mean()
    lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    variance = centred @ centred / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (centred[lag:] @ centred[:-lag]) / n
    if variance <= 1e-300:
        return TestResult(0.0, 1.0)
    statistic = float(d.mean() / np.sqrt(variance / n))
    return TestResult(statistic, float(2 * stats.norm.sf(abs(statistic))))


def traffic_light(breaches: np.ndarray, tail: float) -> str:
    """Basel zone for the latest 250 periods.

    Green while the breach count is below the 95th percentile of what a correct
    model gives, red from the 99.99th. At 99% VaR over 250 days this reproduces the
    published table: green 0-4, yellow 5-9, red 10 or more.
    """
    recent = np.asarray(breaches)[-250:]
    count = int(recent.sum())
    cumulative = stats.binom.cdf(count, len(recent), tail)
    return "red" if cumulative >= 0.9999 else "yellow" if cumulative >= 0.95 else "green"


def evaluate(table: pd.DataFrame, level: float) -> dict[str, float | int | str | bool]:
    """Run every test on the output of `forecast`."""
    tail = 1 - level
    r, var, es = (table[c].to_numpy() for c in ("return", "var", "es"))
    breaches = table["breach"].to_numpy()
    z, es_passed = acerbi_szekely(r, var, es, tail)
    return {
        "periods": len(table),
        "breaches": int(breaches.sum()),
        "expected": len(table) * tail,
        "breach_rate": float(breaches.mean()),
        "kupiec_p": kupiec(breaches, tail).p_value,
        "independence_p": christoffersen(breaches).p_value,
        "coverage_p": conditional_coverage(breaches, tail).p_value,
        "es_statistic": z,
        "es_passed": es_passed,
        "quantile_loss": quantile_loss(r, var, tail),
        "zone": traffic_light(breaches, tail),
    }


def compare(returns: pd.Series, *, level: float = 0.99, window: int) -> pd.DataFrame:
    """Test every model on the same periods, best quantile loss first.

    `loss_vs_normal` is the change in quantile loss from using a model instead of
    the normal one (negative is better), and `loss_p` its Diebold-Mariano p-value.
    """
    tables = {name: forecast(returns, name, level=level, window=window) for name in MODELS}
    losses = {
        name: quantile_losses(t["return"].to_numpy(), t["var"].to_numpy(), 1 - level)
        for name, t in tables.items()
    }
    base = losses["normal"]
    rows = {
        name: evaluate(table, level)
        | {
            "loss_vs_normal": float(losses[name].mean() / base.mean() - 1),
            "loss_p": diebold_mariano(losses[name], base).p_value,
        }
        for name, table in tables.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index").sort_values("quantile_loss")
