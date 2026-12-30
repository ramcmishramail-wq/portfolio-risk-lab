import numpy as np
import pandas as pd
import pytest
from scipy import stats

from risklab import var


def returns_of(values):
    return pd.Series(values, index=pd.bdate_range("2000-01-03", periods=len(values)))


def simulate_garch(n, omega, alpha, beta, dof, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_t(dof, n) * np.sqrt((dof - 2) / dof)
    x, v = np.empty(n), omega / (1 - alpha - beta)
    for t in range(n):
        x[t] = np.sqrt(v) * z[t]
        v = omega + alpha * x[t] ** 2 + beta * v
    return x


@pytest.fixture(scope="module")
def garch_returns():
    return returns_of(simulate_garch(4000, 2e-6, 0.08, 0.90, 6, seed=11))


@pytest.mark.parametrize("model", var.MODELS)
def test_forecasts_never_see_the_future(model, garch_returns):
    full = garch_returns.iloc[:900]
    changed = full.copy()
    changed.iloc[700:] *= -4
    a = var.forecast(full, model, level=0.95, window=300)
    b = var.forecast(changed, model, level=0.95, window=300)
    # Row 700's forecast is made before period 700 happens, so it must match too.
    np.testing.assert_allclose(a["var"].iloc[:401], b["var"].iloc[:401], rtol=1e-12)
    np.testing.assert_allclose(a["es"].iloc[:401], b["es"].iloc[:401], rtol=1e-12)
    assert not np.allclose(a["var"].iloc[401:], b["var"].iloc[401:])


@pytest.mark.parametrize("model", var.MODELS)
def test_es_is_at_least_var(model, garch_returns):
    table = var.forecast(garch_returns.iloc[:1500], model, level=0.975, window=500)
    assert (table["es"] >= table["var"]).all() and (table["var"] > 0).all()


def test_normal_model_matches_the_textbook():
    x = np.random.default_rng(0).normal(0.001, 0.02, 300)
    table = var.forecast(returns_of(x), "normal", level=0.99, window=250)
    past = x[:250]
    assert table["var"].iloc[0] == pytest.approx(-(past.mean() - 2.3263479 * past.std(ddof=1)))
    es = -past.mean() + past.std(ddof=1) * stats.norm.pdf(2.3263479) / 0.01
    assert table["es"].iloc[0] == pytest.approx(es, rel=1e-6)


def test_ewma_recursion_matches_a_plain_loop():
    x = np.random.default_rng(1).normal(0, 0.01, 60)
    v = [np.mean(x[:20] ** 2)]
    for value in x[:-1]:
        v.append(0.94 * v[-1] + 0.06 * value**2)
    np.testing.assert_allclose(var.ewma_volatility(x, 20), np.sqrt(v))


def test_garch_recovers_known_parameters_on_average():
    # One sample of 4,000 leaves a standard error near 0.02 on beta, so average several.
    fits = [var.fit_garch(simulate_garch(4000, 2e-6, 0.08, 0.90, 6, seed)) for seed in range(8)]
    assert np.mean([f.alpha for f in fits]) == pytest.approx(0.08, abs=0.012)
    assert np.mean([f.beta for f in fits]) == pytest.approx(0.90, abs=0.025)
    assert np.mean([f.dof for f in fits]) == pytest.approx(6, abs=0.8)


def test_garch_agrees_with_the_arch_library(garch_returns):
    # Reference: arch 9.0.0, arch_model(100 * x, dist="t").fit() gives these estimates.
    model = var.fit_garch(garch_returns.to_numpy())
    assert model.alpha == pytest.approx(0.096, abs=0.005)
    assert model.beta == pytest.approx(0.865, abs=0.005)
    assert model.dof == pytest.approx(6.417, abs=0.1)


def test_garch_variance_path_matches_a_plain_loop():
    model = var.Garch(mean=0.001, omega=1e-6, alpha=0.1, beta=0.85, dof=5)
    x = np.random.default_rng(2).normal(0, 0.01, 30)
    v = [1e-4]
    for value in x:
        v.append(1e-6 + 0.1 * (value - 0.001) ** 2 + 0.85 * v[-1])
    np.testing.assert_allclose(model.variance(x, 1e-4), v)


def test_right_model_passes_and_wrong_model_fails(garch_returns):
    table = var.compare(garch_returns, level=0.99, window=1000)
    assert table.loc["garch", "kupiec_p"] > 0.05
    assert table.loc["garch", "independence_p"] > 0.05
    assert table.loc["normal", "kupiec_p"] < 0.05


def test_kupiec_by_hand():
    breaches = np.zeros(250, bool)
    breaches[:7] = True
    expected = -2 * np.log(0.99**243 * 0.01**7) + 2 * np.log((243 / 250) ** 243 * (7 / 250) ** 7)
    result = var.kupiec(breaches, 0.01)
    assert result.statistic == pytest.approx(expected)
    assert result.p_value == pytest.approx(stats.chi2.sf(expected, 1))
    # No breaches at all is a valid input: the log(0) terms drop out.
    assert var.kupiec(np.zeros(250, bool), 0.01).statistic == pytest.approx(-500 * np.log(0.99))


def test_christoffersen_flags_clusters_only():
    clustered, spread = np.zeros(1000, bool), np.zeros(1000, bool)
    clustered[100:120] = True
    spread[::50] = True
    assert var.christoffersen(clustered).p_value < 1e-6
    assert var.christoffersen(spread).p_value > 0.05


def test_traffic_light_reproduces_the_basel_table():
    def zone(count):
        breaches = np.zeros(400, bool)
        breaches[150 : 150 + count] = True
        breaches[:50] = True  # older than 250 periods, so ignored
        return var.traffic_light(breaches, 0.01)

    zones = [zone(k) for k in range(12)]
    assert zones == ["green"] * 5 + ["yellow"] * 5 + ["red"] * 2


def test_es_test_is_near_zero_for_the_truth_and_negative_when_es_is_too_low():
    r = np.random.default_rng(5).normal(0, 0.01, 50_000)
    z = stats.norm.ppf(0.025)
    v = np.full(len(r), -0.01 * z)
    es = np.full(len(r), 0.01 * stats.norm.pdf(z) / 0.025)
    statistic, passed = var.acerbi_szekely(r, v, es, 0.025)
    assert abs(statistic) < 0.06 and passed
    assert not var.acerbi_szekely(r, v / 2, es / 2, 0.025)[1]


def test_quantile_loss_prefers_the_true_quantile():
    r = np.random.default_rng(6).normal(size=100_000)
    losses = [var.quantile_loss(r, np.full(len(r), v), 0.05) for v in (1.2, 1.645, 2.1)]
    assert np.argmin(losses) == 1


def test_bad_settings_are_refused(garch_returns):
    with pytest.raises(ValueError, match="level"):
        var.forecast(garch_returns, "normal", level=0.01, window=100)
    with pytest.raises(ValueError, match="window"):
        var.forecast(garch_returns, "normal", window=5000)


def test_diebold_mariano_by_hand_and_under_the_null():
    # With n = 50 the rule gives three lags; rebuild the statistic term by term.
    rng = np.random.default_rng(8)
    a, b = rng.normal(size=(2, 50))
    d = a - b - (a - b).mean()
    long_run = sum(d * d) / 50
    for lag in (1, 2, 3):
        long_run += 2 * (1 - lag / 4) * sum(d[lag:] * d[:-lag]) / 50
    result = var.diebold_mariano(a, b)
    assert result.statistic == pytest.approx((a - b).mean() / np.sqrt(long_run / 50))
    rejections = [
        var.diebold_mariano(*rng.normal(size=(2, 500))).p_value < 0.05 for _ in range(1000)
    ]
    assert np.mean(rejections) == pytest.approx(0.05, abs=0.025)
    assert var.diebold_mariano(a, a).p_value == 1


def test_compare_finds_garch_better_than_normal_on_garch_data(garch_returns):
    table = var.compare(garch_returns, level=0.95, window=1000)
    assert table.loc["garch", "loss_vs_normal"] < 0 and table.loc["garch", "loss_p"] < 0.05
    assert table.loc["normal", "loss_vs_normal"] == 0
