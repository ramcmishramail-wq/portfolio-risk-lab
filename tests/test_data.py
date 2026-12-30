import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risklab.data import DataError, infer_periods_per_year, load_csv, load_dataset


def write(tmp_path, text):
    path = tmp_path / "prices.csv"
    path.write_text(text)
    return path


def dated(values, header="date,A,B"):
    days = pd.bdate_range("2024-01-01", periods=len(values))
    return "\n".join([header, *(f"{d.date()},{v}" for d, v in zip(days, values, strict=True))])


@pytest.mark.parametrize("name", ["multi-asset", "currencies"])
def test_bundled_data_is_complete_and_aligned(name):
    data = load_dataset(name)
    assert data.returns.index.equals(data.risk_free.index)
    assert np.isfinite(data.returns.to_numpy()).all()
    assert np.isfinite(data.risk_free.to_numpy()).all()
    for start, end in data.episodes.values():
        assert len(data.prices.loc[start:end]) >= 2


def test_bundled_data_shows_known_market_events(multi, fx):
    assert multi.periods_per_year == 12 and fx.periods_per_year == 252
    # The Swiss National Bank dropped its euro cap on 15 January 2015.
    assert fx.returns["CHF"].idxmax() == pd.Timestamp("2015-01-15")
    # Sterling's worst day in the sample is the morning after the Brexit vote.
    assert fx.returns["GBP"].idxmin() == pd.Timestamp("2016-06-24")
    assert multi.returns["US stocks"].idxmin() == pd.Timestamp("2008-10-01")


def test_risk_free_uses_the_rate_known_at_the_start(multi):
    raw = pd.read_csv(Path(__file__).parents[1] / "src/risklab/data/multi_asset.csv", index_col=0)[
        "risk_free"
    ]
    assert multi.risk_free.iloc[0] == pytest.approx((1 + raw.iloc[0]) ** (1 / 12) - 1)
    assert multi.risk_free.iloc[-1] == pytest.approx((1 + raw.iloc[-2]) ** (1 / 12) - 1)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (["1,2", "1,", "1,2", "1,2"], "1 missing prices, the first on 2024-01-02"),
        (["1,2", "1,-3", "1,2", "1,2"], "zero, negative"),
        (["1,2", "1,abc", "1,2", "1,2"], "contains text"),
        (["1,2"], "At least three dates"),
    ],
)
def test_bad_prices_are_rejected_with_a_reason(tmp_path, values, message):
    with pytest.raises(DataError, match=message):
        load_csv(write(tmp_path, dated(values)))


def test_duplicate_and_unreadable_dates(tmp_path):
    with pytest.raises(DataError, match="Duplicate date: 2024-01-02"):
        load_csv(write(tmp_path, "date,A\n2024-01-01,1\n2024-01-02,1\n2024-01-02,2\n"))
    with pytest.raises(DataError, match="dates"):
        load_csv(write(tmp_path, "date,A\nx,1\ny,1\nz,2\n"))
    with pytest.raises(DataError, match="No such file"):
        load_csv(tmp_path / "missing.csv")


def test_csv_is_sorted_and_uses_the_given_risk_free_rate(tmp_path):
    lines = dated([f"{100 + i},{50 + i}" for i in range(10)]).split("\n")
    data = load_csv(write(tmp_path, "\n".join([lines[0], *reversed(lines[1:])])), risk_free=0.05)
    assert data.prices["A"].iloc[0] == 100
    assert data.risk_free.iloc[0] == pytest.approx(1.05 ** (1 / 252) - 1)


@pytest.mark.parametrize(
    ("freq", "expected"), [("B", 252), ("W", 52), ("MS", 12), ("QS", 4), ("YS", 1)]
)
def test_frequency_detection(freq, expected):
    assert infer_periods_per_year(pd.date_range("2000-01-01", periods=30, freq=freq)) == expected


def test_bond_return_matches_discounting_every_cash_flow():
    path = Path(__file__).parents[1] / "scripts" / "build_data.py"
    spec = importlib.util.spec_from_file_location("build_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old, new = 0.05, 0.06
    # Twenty semi-annual payments, each one month closer than when the bond was bought.
    times = [k - 1 / 6 for k in range(1, 21)]
    value = sum(old / 2 / (1 + new / 2) ** t for t in times) + 1 / (1 + new / 2) ** times[-1]
    assert module.bond_total_return(pd.Series([old, new])).iloc[1] == pytest.approx(value - 1)
    # With no change in yield the bond simply earns one month of it.
    flat = module.bond_total_return(pd.Series([old, old])).iloc[1]
    assert flat == pytest.approx(1.025 ** (1 / 6) - 1)
