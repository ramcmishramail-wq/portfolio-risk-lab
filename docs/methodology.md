# Methodology

## Backtest

At each rebalance *t*, weights are estimated on periods *t − lookback* to *t − 1* and
earn the return of period *t*. Between rebalances they drift with prices. Trading cost is
`sum(|target − drifted|) × cost_bps / 10,000`, taken from the portfolio before that
period's return, and it includes the first purchase. "Traded per year" adds buys and
sells, so replacing the whole portfolio counts as 200%.

`tests/test_backtest.py` rewrites all returns after a cut-off date and checks that no
earlier weight or return changes, for every strategy. `tests/test_var.py` does the same
for every VaR model.

## Portfolio construction

All portfolios are long-only and fully invested.

| Strategy | Method |
|---|---|
| Equal weight | 1/n. The benchmark |
| Inverse volatility | Weights proportional to 1/volatility |
| Minimum variance | Quadratic programme |
| Maximum Sharpe | Convex reformulation: minimise *y′Σy* with *(μ − r)′y = 1*, then rescale. If no asset beat the risk-free rate in the window, minimum variance is used |
| Risk parity | Spinu's convex problem, *½x′Σx − Σ bᵢ ln xᵢ*, by coordinate descent |
| Hierarchical risk parity | López de Prado (2016): cluster by correlation, split risk down the tree |
| Minimum CVaR | Rockafellar and Uryasev (2000) linear programme on past periods, at 95% |

Covariance estimators: sample, exponentially weighted, and Ledoit-Wolf (2004) shrinkage
towards a scaled identity matrix (the default).

## Is the difference real?

Each strategy's Sharpe ratio is compared with equal weight using a paired stationary
bootstrap (Politis and Romano, 1994). Blocks average 12 periods, and the same blocks are
drawn for both strategies, so shared market moves cancel. The interval is the 2.5th to
97.5th percentile. It is not adjusted for making six comparisons.

## VaR and expected shortfall

| Model | Idea |
|---|---|
| Historical | Quantile of the last *window* returns |
| Normal | Mean and standard deviation of the window |
| Cornish-Fisher | Normal quantile adjusted for skew and kurtosis |
| EWMA normal | RiskMetrics volatility, decay 0.94, zero mean |
| Filtered historical | Past returns divided by their own EWMA volatility, rescaled to today's |
| GARCH-t | GARCH(1,1), Student-t shocks, variance targeting, refitted every 63 periods |

The GARCH estimates agree with the `arch` library to within 0.005 on alpha and beta in a
test sample, and the Ledoit-Wolf matrix equals scikit-learn's.

| Check | Question |
|---|---|
| Kupiec (1995) | Is the number of breaches right? |
| Christoffersen (1998) | Is a breach more likely right after another one? |
| Acerbi-Szekely (2014), second test | Are losses beyond VaR as large as forecast? The −0.70 cut-off was derived for 97.5% and 250 periods, so it is a rule of thumb at other settings |
| Quantile loss | Which model is most accurate overall? Used for ranking |
| Basel traffic light | How do the latest 250 periods look? |

## Stress tests and simulation

- **Replay** holds the latest weights, without trading, through named past episodes.
- **Shock** moves the assets you name and gives the others their conditional expectation
  from the covariance matrix. Correlations often rise in real crises, so it can understate
  losses.
- **Simulation** resamples blocks of the strategy's own backtest returns. It cannot
  produce a decade worse than its history allows, so read the lower band as optimistic.

## Known limits

- Two small universes. Four assets and eight currencies cannot show how the optimisers
  behave with hundreds of assets.
- The assets were chosen today, knowing that they survived.
- Costs are proportional. There is no market impact, tax or fund fee.
- Settings such as the 120-month lookback were set once and not tuned, but other
  reasonable settings give other numbers.

## References

- Acerbi, C. and Szekely, B. (2014). Backtesting expected shortfall. *Risk*.
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*.
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*.
- López de Prado, M. (2016). Building diversified portfolios that outperform out of sample. *Journal of Portfolio Management*.
- Politis, D. and Romano, J. (1994). The stationary bootstrap. *Journal of the American Statistical Association*.
- Rockafellar, R. T. and Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*.
- Spinu, F. (2013). An algorithm for computing risk parity weights. SSRN.
- Working, H. (1960). Note on the correlation of first differences of averages in a random chain. *Econometrica*.
