"""Rebuild the bundled datasets from their public sources.

    python scripts/build_data.py [--raw-dir DIR]

Files are downloaded into DIR (default: a temporary directory). Files already
there are reused, which makes a rebuild from saved downloads repeatable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://raw.githubusercontent.com/datasets"
SOURCES = {
    "sp500.csv": f"{BASE}/s-and-p-500/main/data/data.csv",
    "gold.csv": f"{BASE}/gold-prices/main/data/monthly.csv",
    "silver.csv": f"{BASE}/silver-prices/main/data/monthly.csv",
    "us10y.csv": f"{BASE}/bond-yields-us-10y/main/data/monthly.csv",
    "fx.csv": f"{BASE}/exchange-rates/main/data/daily.csv",
}
CURRENCIES = {
    "Euro": "EUR",
    "Japan": "JPY",
    "United Kingdom": "GBP",
    "Switzerland": "CHF",
    "Canada": "CAD",
    "Australia": "AUD",
    "India": "INR",
    "Mexico": "MXN",
}
OUT = Path(__file__).resolve().parents[1] / "src" / "risklab" / "data"
# US residents could legally own gold bullion again from 31 December 1974.
MONTHLY_START = "1975-01-01"


def bond_total_return(yields: pd.Series) -> pd.Series:
    """Monthly return of buying a 10-year par bond and selling it a month later.

    `yields` is in decimals. The bond pays semi-annual coupons at last month's
    yield and is repriced at this month's yield with one month less to run.
    """
    coupon, y = yields.shift(1), yields
    discount = (1 + y / 2) ** -20
    price_with_full_term = coupon / y * (1 - discount) + discount
    return price_with_full_term * (1 + y / 2) ** (1 / 6) - 1


def monthly(raw: Path) -> pd.DataFrame:
    def read(name: str) -> pd.DataFrame:
        frame = pd.read_csv(raw / name).rename(
            columns={"date": "Date", "price_usd_per_troy_ounce": "Price"}
        )
        frame = frame.set_index("Date")
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).to_period("M").to_timestamp()
        return frame

    sp = read("sp500.csv")
    stocks = (sp["SP500"] + sp["Dividend"] / 12) / sp["SP500"].shift(1) - 1
    yields = read("us10y.csv")["Rate"] / 100
    returns = pd.DataFrame(
        {
            "US stocks": stocks,
            "US 10y Treasuries": bond_total_return(yields),
            "Gold": read("gold.csv")["Price"].pct_change(fill_method=None),
            "Silver": read("silver.csv")["Price"].pct_change(fill_method=None),
        }
    )
    # The dividend series ends first, so the sample ends there: no guessed dividends.
    returns = returns.loc[MONTHLY_START : sp["Dividend"].last_valid_index()]
    if returns.isna().any().any():
        raise SystemExit(f"Gaps in the monthly data:\n{returns[returns.isna().any(axis=1)]}")
    levels = 100 * (1 + returns).cumprod()
    base = returns.index[0] - pd.offsets.MonthBegin(1)
    levels = pd.concat([pd.DataFrame(100.0, index=[base], columns=levels.columns), levels])
    levels["risk_free"] = yields.reindex(levels.index)
    levels["cpi"] = sp["Consumer Price Index"].reindex(levels.index)
    if levels.isna().any().any():
        raise SystemExit("Gaps in the yield or consumer price data")
    return levels.round(6)


def daily(raw: Path) -> pd.DataFrame:
    fx = pd.read_csv(raw / "fx.csv", parse_dates=["Date"])
    fx = fx[fx["Country"].isin(list(CURRENCIES))]
    table = fx.pivot(index="Date", columns="Country", values="Exchange rate")
    usd_value = (1 / table[list(CURRENCIES)]).rename(columns=CURRENCIES)
    # Keep only days on which every currency was quoted.
    usd_value = usd_value.dropna()
    if not np.isfinite(usd_value.to_numpy()).all():
        raise SystemExit("Non-finite exchange rate")
    return usd_value.map(lambda v: float(f"{v:.7g}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    raw = args.raw_dir or Path(tempfile.mkdtemp(prefix="risklab-"))
    raw.mkdir(parents=True, exist_ok=True)

    manifest: dict = {"built": datetime.now(UTC).date().isoformat(), "sources": {}, "outputs": {}}
    for name, url in SOURCES.items():
        path = raw / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        manifest["sources"][name] = {
            "url": url,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    for name, frame in {"multi_asset.csv": monthly(raw), "currencies.csv": daily(raw)}.items():
        frame.to_csv(OUT / name, index_label="date", date_format="%Y-%m-%d")
        manifest["outputs"][name] = {
            "rows": len(frame),
            "first": str(frame.index[0].date()),
            "last": str(frame.index[-1].date()),
        }
        print(name, manifest["outputs"][name])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
