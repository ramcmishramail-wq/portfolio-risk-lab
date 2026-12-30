# Data

Both datasets are real, ship with the package, and can be rebuilt with
`python scripts/build_data.py`. The sources keep updating, so a rebuild gives newer
numbers. `src/risklab/data/manifest.json` records the build date and the SHA-256 of
every source file used.

## `multi-asset`: monthly, December 1974 to September 2026

| Column | Built from | Method |
|---|---|---|
| US stocks | S&P 500 level and dividends, [Robert Shiller](https://shillerdata.com/) via [datasets/s-and-p-500](https://github.com/datasets/s-and-p-500) | Price change plus one twelfth of the annual dividend |
| US 10y Treasuries | 10-year yield, Federal Reserve H.15 via [datasets/bond-yields-us-10y](https://github.com/datasets/bond-yields-us-10y) | Buy a 10-year par bond, reprice it a month later at the new yield |
| Gold | World Bank Pink Sheet via [datasets/gold-prices](https://github.com/datasets/gold-prices) | Price change |
| Silver | World Bank Pink Sheet via [datasets/silver-prices](https://github.com/datasets/silver-prices) | Price change |
| `risk_free` | The same 10-year yield | Annual rate; the rate at the start of a month applies to that month |
| `cpi` | US consumer price index, Bureau of Labor Statistics, from the same Shiller file | Used only to express results after inflation, never to choose weights |

The sample starts in 1975 because US residents could not freely own gold bullion before
31 December 1974. It ends where Shiller's dividends end, so no dividend is guessed.

**Main limitation: these are monthly averages, not month-end prices.** Averaging smooths
the series. For a random walk it cuts the variance of changes by about a third and
creates an autocorrelation of about 0.25 (Working, 1960). Expect real volatility and
drawdowns to be worse than shown, and do not test momentum rules on this data.

## `currencies`: daily, January 1999 to December 2026

US dollar value of EUR, JPY, GBP, CHF, CAD, AUD, INR and MXN, from the Federal Reserve
H.10 release via [datasets/exchange-rates](https://github.com/datasets/exchange-rates).
The source gives four decimal places. Days without a quote for all eight are dropped, not
filled. Returns are spot only: the interest earned on each currency is missing, which
matters most for high-rate currencies such as INR and MXN.

## Licences

The source packages are published under the
[Public Domain Dedication and License](https://opendatacommons.org/licenses/pddl/1-0/),
except the silver package, which follows the World Bank's terms. World Bank prices (gold
and silver) are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): credit "World
Bank Commodity Price Data (The Pink Sheet)". They were changed here from prices to index
levels. None of these sources endorses this project.
