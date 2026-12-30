import numpy as np
import pandas as pd
import pytest

from risklab.data import Dataset, load_dataset


@pytest.fixture(scope="session")
def multi() -> Dataset:
    return load_dataset("multi-asset")


@pytest.fixture(scope="session")
def fx() -> Dataset:
    return load_dataset("currencies")


@pytest.fixture
def random_returns() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    mix = rng.normal(size=(5, 5)) * 0.004 + np.diag([0.01, 0.02, 0.03, 0.015, 0.025])
    index = pd.bdate_range("2020-01-01", periods=600)
    mean = [0.0004, 0.0008, 0.001, 0.0002, 0.0006]
    return pd.DataFrame(rng.normal(size=(600, 5)) @ mix + mean, index=index, columns=list("ABCDE"))


def make_dataset(returns: pd.DataFrame, **options) -> Dataset:
    first = returns.index[0] - pd.Timedelta(days=1)
    base = pd.DataFrame(1.0, index=[first], columns=returns.columns)
    prices = 100 * pd.concat([base, (1 + returns).cumprod()])
    settings = {
        "name": "test",
        "periods_per_year": 252,
        "risk_free": pd.Series(0.0, index=returns.index),
        "lookback": 60,
        "rebalance_every": 21,
    } | options
    return Dataset(prices=prices, **settings)
