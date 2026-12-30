# Portfolio Risk Lab

Choose a portfolio, test it honestly on real market history, and find out whether its risk
forecasts can be trusted. A Python library, a command line tool, and an interactive report
in one HTML file.

**[Open the live reports](https://ramcmishramail-wq.github.io/portfolio-risk-lab/)**

![Report for a risk parity portfolio](docs/report.png)

- **Seven portfolio strategies**, from equal weight to maximum Sharpe, risk parity and minimum CVaR
- **Walk-forward backtests** with drifting weights and trading costs, tested for look-ahead
- **Your own portfolio too**: put in the weights you hold and get the same analysis, after inflation
- **Checks on the results themselves**: correction for testing many strategies, other settings, each decade, break-even costs
- **Six VaR and expected shortfall models**, including GARCH, each checked with standard statistical tests
- **Stress tests and simulations**: replay past crises, invent a shock, project savings
- **Real data included**: US stocks, Treasuries, gold and silver since 1975, and eight currencies daily since 1999

## What it found

**1. Smarter weighting looked better than equal weighting, but 41 years cannot prove it.**
Four assets, January 1985 to September 2026, rebalanced quarterly at 10 bps per trade:

| Strategy | Return | After inflation | Volatility | Sharpe | Deepest drawdown | Sharpe vs equal weight (95% range) | Adjusted p |
|---|--:|--:|--:|--:|--:|--:|--:|
| Equal weight | 8.3% | 5.3% | 9.2% | 0.41 | −25.9% | benchmark | |
| Inverse volatility | 8.4% | 5.4% | 6.9% | 0.52 | −19.1% | +0.11 (+0.03 to +0.22) | 0.053 |
| Minimum variance | 7.6% | 4.6% | 5.3% | 0.53 | −17.7% | +0.12 (−0.15 to +0.41) | 0.502 |
| **Risk parity** | 8.3% | 5.3% | 6.3% | 0.55 | −17.8% | +0.14 (+0.02 to +0.28) | 0.092 |
| Hierarchical risk parity | 7.8% | 4.8% | 5.4% | 0.56 | −17.0% | +0.15 (−0.09 to +0.42) | 0.363 |
| Maximum Sharpe | 10.3% | 7.3% | 9.0% | 0.62 | −23.4% | +0.21 (−0.10 to +0.55) | 0.363 |
| Minimum CVaR | 7.2% | 4.3% | 5.8% | 0.43 | −17.7% | +0.03 (−0.24 to +0.32) | 0.861 |

Taken one at a time, inverse volatility and risk parity seem to win: their ranges sit above
zero. But six strategies were tried, and the best of six will often look good by luck. The
adjusted p-value corrects for that, and none falls below the usual 0.05. What did hold up is
the lower risk: every strategy had a smaller worst loss than equal weight.

The familiar 60% stocks and 40% Treasuries mix, held throughout, had a Sharpe ratio of 0.67 and
returned 6.9% a year after inflation. Yet stocks carry 85% of its risk today, and it lost
21% in a replay of the 2008 crisis, when risk parity lost almost nothing.

**2. The same methods did not help with currencies.** Every optimiser had a lower Sharpe
ratio than equal weight. For five of the six that remains clear after the same correction.

**3. The textbook VaR model fails when it matters.** For an equal-weight currency
portfolio, 6,006 daily forecasts at 99% should be breached about 60 times:

| Model | Breaches | Right number? (p) | Independent? (p) | Tail losses as forecast? |
|---|--:|--:|--:|--:|
| Filtered historical | 73 | 0.105 | 0.906 | yes |
| GARCH-t | 73 | 0.105 | 0.906 | yes |
| Cornish-Fisher | 55 | 0.506 | 0.106 | yes |
| Historical | 77 | 0.035 | 0.003 | yes |
| EWMA normal | 105 | <0.001 | 0.158 | no |
| Normal | 109 | <0.001 | <0.001 | no |

The normal model was breached 1.8 times as often as promised, and its breaches cluster.
Filtered historical simulation cut its forecast error by 14% (Diebold-Mariano p = 0.006).

**4. The "best" portfolio is mostly a mirage.** On simulated markets, where the right answer
is known, each strategy saw ten years of monthly history. This is the share of the best
possible Sharpe ratio it really achieved, averaged over 200 markets:

| Strategy | 5 assets | 20 assets | 50 assets |
|---|--:|--:|--:|
| Inverse volatility | 92% | 86% | 80% |
| Equal weight | 91% | 86% | 80% |
| Risk parity | 91% | 85% | 79% |
| Hierarchical risk parity | 89% | 84% | 79% |
| Minimum variance | 85% | 75% | 71% |
| Minimum CVaR | 82% | 73% | 68% |
| Maximum Sharpe | 79% | 72% | 69% |

With 50 assets, the maximum Sharpe portfolio showed a Sharpe ratio of 1.03 on the history it
was fitted to and really delivered 0.28. The simulated assets resemble stocks that share one
market, which suits equal weighting. Other markets would give other gaps.

> The monthly data are averages, which makes volatility and drawdowns look milder than an
> investor would have felt. Read [the data notes](docs/data.md) before quoting any number.

## Quick start

Needs Python 3.11 or later. From a copy of this repository:

```bash
pip install -e .
risklab backtest                          # compare all strategies
risklab report -o report.html             # build the interactive report
```

More commands:

```bash
risklab optimize --strategy max-sharpe --max-weight 0.4
risklab optimize --weights "US stocks=60%" --weights "US 10y Treasuries=40%"   # where is my risk?
risklab robustness                        # could the result be luck?
risklab experiment --trials 200           # simulated markets with known answers
risklab report --settings-grid            # adds nine other settings to the report
risklab var --dataset currencies --strategy equal-weight --level 0.99
risklab stress --shock "Gold=-20%" --shock "US stocks=-30%"
risklab simulate --years 20 --start 10000 --contribution 200 --goal 100000 --real
```

Use your own prices with `--prices my.csv`: dates like `2024-01-31` in the first column,
then one column per asset. `--weights` works with every analysis command. Optional `risk_free` (annual
rate) and `cpi` (price index) columns are used if present. Missing or impossible prices are reported, never filled in.

## Use it from Python

```python
from risklab import load_dataset, make_strategy, walk_forward
from risklab import var

data = load_dataset("multi-asset")
result = walk_forward(data, make_strategy("risk-parity"), cost_bps=10)

print(result.summary()["sharpe"])
print(var.compare(result.returns, level=0.95, window=120))
```

A strategy is any function from past returns and the risk-free rate to weights, so your
own idea gets the same treatment:

```python
def lowest_volatility_asset(history, risk_free):
    return (history.std() == history.std().min()).astype(float)


walk_forward(data, lowest_volatility_asset).summary()
```

## Live reports

- [US stocks, Treasuries, gold and silver](https://ramcmishramail-wq.github.io/portfolio-risk-lab/multi-asset.html), monthly
- [Eight currencies against the US dollar](https://ramcmishramail-wq.github.io/portfolio-risk-lab/currencies.html), daily

Each is one file that also works offline.

## How it is built

| Path | What it does |
|---|---|
| `src/risklab/data/` | Loading and checking prices; the bundled datasets |
| `src/risklab/optimize.py`, `covariance.py` | Portfolio construction |
| `src/risklab/backtest.py`, `metrics.py` | Walk-forward engine, statistics, bootstrap |
| `src/risklab/robustness.py`, `experiment.py` | Is the result luck, and what does estimation error cost? |
| `src/risklab/var.py` | Risk forecasts and the tests of them |
| `src/risklab/stress.py`, `simulate.py` | Scenarios and projections |
| `src/risklab/report.py`, `templates/` | The HTML report |
| `scripts/build_data.py` | Rebuilds the datasets from public sources |

Formulas, assumptions and references are in [docs/methodology.md](docs/methodology.md).

```bash
pip install -e ".[dev]"
pytest && ruff check . && mypy
```

The tests check optimisers against brute-force search, risk statistics against hand
calculations, and GARCH and shrinkage estimates against established libraries.

## Licence

Code: [MIT](LICENSE). Data: see [sources and licences](docs/data.md#licences).

For learning and research. This is not investment advice.
