"""Price loading, validation and the bundled datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

RISK_FREE_COLUMN = "risk_free"
CPI_COLUMN = "cpi"


class DataError(ValueError):
    """The price data cannot be used as given."""


@dataclass(frozen=True)
class Dataset:
    """Prices plus what is needed to interpret them.

    `risk_free` is the per-period risk-free return *earned over* each return
    period, so it lines up with `returns` and uses no future information.
    `inflation` is the rise in consumer prices over each return period, if known.
    """

    name: str
    prices: pd.DataFrame
    periods_per_year: int
    risk_free: pd.Series
    description: str = ""
    caveats: tuple[str, ...] = ()
    # Sensible walk-forward settings for this data's frequency.
    lookback: int = 0
    rebalance_every: int = 0
    episodes: dict[str, tuple[str, str]] = field(default_factory=dict)
    inflation: pd.Series | None = None

    @property
    def returns(self) -> pd.DataFrame:
        return self.prices.pct_change(fill_method=None).iloc[1:]


@dataclass(frozen=True)
class _Bundled:
    file: str
    description: str
    caveats: tuple[str, ...]
    lookback: int
    rebalance_every: int
    episodes: dict[str, tuple[str, str]]


BUNDLED: dict[str, _Bundled] = {
    "multi-asset": _Bundled(
        file="multi_asset.csv",
        description="US stocks, 10-year Treasuries, gold and silver, monthly since 1975 (USD)",
        caveats=(
            "Prices are monthly averages, not month-end closes. Averaging lowers measured "
            "volatility and drawdowns and adds artificial autocorrelation.",
            "Treasury returns are derived from the 10-year yield, not from a traded fund.",
            "The risk-free rate is the 10-year Treasury yield, because no bill rate is bundled. "
            "It is usually above the bill rate, so Sharpe ratios are on the low side.",
            "Fund fees, taxes and metal storage costs are not included.",
        ),
        lookback=120,
        rebalance_every=3,
        episodes={
            "Early 1980s recession": ("1980-11-01", "1982-08-01"),
            "October 1987 crash": ("1987-08-01", "1987-12-01"),
            "Dot-com bust": ("2000-08-01", "2003-02-01"),
            "Global financial crisis": ("2007-10-01", "2009-03-01"),
            "Covid shock": ("2020-01-01", "2020-04-01"),
            "2022 inflation and rate rises": ("2021-12-01", "2022-10-01"),
        },
    ),
    "currencies": _Bundled(
        file="currencies.csv",
        description="Eight currencies against the US dollar, daily since 1999",
        caveats=(
            "Returns are spot moves only. Interest earned or paid on each currency is missing.",
            "Days on which any of the eight currencies had no quote are left out.",
            "The risk-free rate is set to zero, because spot moves are already close to "
            "excess returns before interest differentials.",
        ),
        lookback=504,
        rebalance_every=21,
        episodes={
            "Global financial crisis": ("2008-07-15", "2009-03-09"),
            "Taper tantrum": ("2013-05-21", "2013-09-05"),
            "Swiss franc unpegged": ("2015-01-14", "2015-01-20"),
            "Brexit vote": ("2016-06-23", "2016-07-08"),
            "Covid shock": ("2020-02-20", "2020-03-23"),
            "2022 dollar surge": ("2022-01-14", "2022-09-27"),
        },
    ),
}


def infer_periods_per_year(index: pd.DatetimeIndex) -> int:
    """Map the typical gap between dates to 252, 52, 12, 4 or 1 periods a year."""
    if len(index) < 3:
        raise DataError("At least three dates are needed to infer the data frequency.")
    gap = float(np.median(np.diff(index.to_numpy()).astype("timedelta64[D]").astype(float)))
    for limit, periods in ((4, 252), (10, 52), (45, 12), (135, 4), (500, 1)):
        if gap <= limit:
            return periods
    raise DataError(f"Dates are {gap:.0f} days apart, which is too sparse to analyse.")


def validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Return clean, sorted prices or raise `DataError` naming the problem.

    Gaps are an error, never filled silently: forward-filled prices create fake
    zero returns, which lower measured risk.
    """
    if prices.empty or prices.shape[1] == 0:
        raise DataError("The price table is empty.")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise DataError("The first column must contain dates.")
    if prices.index.hasnans:
        raise DataError("Some dates could not be read.")
    if prices.index.has_duplicates:
        first = prices.index[prices.index.duplicated()][0]
        raise DataError(f"Duplicate date: {first.date()}.")
    if prices.columns.has_duplicates:
        raise DataError("Two columns have the same name.")
    prices = prices.sort_index()
    for column in prices:
        try:
            values = prices[column].to_numpy(dtype=float)
        except (TypeError, ValueError):
            raise DataError(f"Column {column!r} contains text, not prices.") from None
        if np.isnan(values).any():
            where = prices.index[np.isnan(values)][0].date()
            raise DataError(
                f"Column {column!r} has {int(np.isnan(values).sum())} missing prices, "
                f"the first on {where}. Drop the column or trim the dates."
            )
        if not np.isfinite(values).all() or (values <= 0).any():
            raise DataError(f"Column {column!r} contains zero, negative or infinite prices.")
    return prices.astype(float)


def load_csv(path: str | Path, *, risk_free: float = 0.0) -> Dataset:
    """Load prices from a CSV: dates in the first column, one asset per other column.

    `risk_free` is an annual rate in decimals, used when the file has no
    `risk_free` column of annual rates. A `cpi` column holding a consumer price
    index turns on results after inflation.
    """
    path = Path(path)
    try:
        frame = pd.read_csv(path, index_col=0)
    except FileNotFoundError:
        raise DataError(f"No such file: {path}") from None
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise DataError(f"Could not read {path} as CSV: {error}") from None
    try:
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, format="ISO8601"))
    except (ValueError, TypeError):
        raise DataError("The first column must contain dates written like 2024-01-31.") from None
    return _assemble(path.stem, frame, risk_free=risk_free)


def load_dataset(name: str) -> Dataset:
    """Load one of the bundled datasets listed in `BUNDLED`."""
    if name not in BUNDLED:
        raise DataError(f"Unknown dataset {name!r}. Choose from: {', '.join(BUNDLED)}.")
    info = BUNDLED[name]
    with files("risklab.data").joinpath(info.file).open() as handle:
        frame = pd.read_csv(handle, index_col=0, parse_dates=True)
    base = _assemble(name, frame, risk_free=0.0)
    return Dataset(
        name=name,
        prices=base.prices,
        periods_per_year=base.periods_per_year,
        risk_free=base.risk_free,
        description=info.description,
        caveats=info.caveats,
        lookback=info.lookback,
        rebalance_every=info.rebalance_every,
        episodes=info.episodes,
        inflation=base.inflation,
    )


def _assemble(name: str, frame: pd.DataFrame, *, risk_free: float) -> Dataset:
    frame = frame.sort_index()
    annual = None
    if RISK_FREE_COLUMN in frame:
        annual = pd.to_numeric(frame.pop(RISK_FREE_COLUMN), errors="coerce")
        if annual.isna().any() or (annual <= -1).any():
            raise DataError("The risk_free column has missing or invalid annual rates.")
    inflation = None
    if CPI_COLUMN in frame:
        # The index must be positive and complete, exactly like a price.
        level = validate_prices(frame[[CPI_COLUMN]])[CPI_COLUMN]
        inflation = level.pct_change(fill_method=None).iloc[1:].rename("inflation")
        frame = frame.drop(columns=CPI_COLUMN)
    prices = validate_prices(frame)
    periods = infer_periods_per_year(pd.DatetimeIndex(prices.index))
    if annual is None:
        annual = pd.Series(risk_free, index=prices.index)
    # The rate known at the start of a period is the one earned over it.
    per_period = ((1 + annual) ** (1 / periods) - 1).shift(1).iloc[1:]
    lookback = {252: 504, 52: 156, 12: 60, 4: 40, 1: 20}[periods]
    return Dataset(
        name=name,
        prices=prices,
        periods_per_year=periods,
        risk_free=per_period.rename("risk_free"),
        lookback=lookback,
        rebalance_every={252: 21, 52: 4, 12: 3, 4: 1, 1: 1}[periods],
        inflation=inflation,
    )
