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
| Minimum variance | The same exact solver, with every asset's reward set to one |
| Maximum Sharpe | Solved exactly as a non-negative least squares problem, with or without weight limits. If no asset beat the risk-free rate in the window, minimum variance is used |
| Risk parity | Spinu's convex problem, *½x′Σx − Σ bᵢ ln xᵢ*, by coordinate descent |
| Hierarchical risk parity | López de Prado (2016): cluster by correlation, split risk down the tree |
| Minimum CVaR | Rockafellar and Uryasev (2000) linear programme on past periods, at 95% |

Covariance estimators: sample, exponentially weighted, and Ledoit-Wolf (2004) shrinkage
towards a scaled identity matrix (the default).

A portfolio given with `--weights` is rebalanced back to those weights on the same schedule
and pays the same costs.

## Is the difference real?

**Range.** Each strategy's Sharpe ratio is compared with equal weight using a paired
stationary bootstrap (Politis and Romano, 1994). Blocks average 12 periods, and the same
blocks are drawn for both strategies, so shared market moves cancel. The interval is the
2.5th to 97.5th percentile and treats each comparison on its own.

**Adjusted p-value.** Trying six strategies gives luck six chances. The Romano-Wolf (2005)
step-down compares each statistic with the largest one that chance produces across all the
strategies still in play, using the same bootstrap draws for all of them. It controls the
chance of even one false claim. A test in `tests/test_robustness.py` simulates eight
strategies with no edge: plain tests claim a winner far more often than 5% of the time, the
adjusted ones do not.

**Other settings.** The settings grid repeats every backtest with other lookbacks and
rebalancing gaps. All runs cover the same dates, starting after the longest lookback, so
only the settings differ. That is why its numbers differ slightly from the main table.

**Break-even cost.** The trading cost at which the Sharpe advantage is gone, with both sides
paying the same rate. Costs do not affect the weights, so this is exact.

## The simulated-market experiment

Each simulated market has one common factor (15% volatility and a 5% premium a year, betas
from 0.5 to 1.5), independent noise of 10% to 30% a year, and a small random alpha for each
asset (1% a year standard deviation). A strategy sees 120 months of simulated returns. Its
weights are then scored with the true means and covariances, as a share of the best Sharpe
ratio any long-only portfolio could have. Because betas centre on one, equal weighting is a
strong competitor by design. The experiment shows how much estimation error costs in such a
market, not that equal weighting is best everywhere.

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
| Diebold-Mariano (1995) | Is a model's quantile loss really different from the normal model's? Uses Newey-West errors |
| Basel traffic light | How do the latest 250 periods look? |

## Stress tests and simulation

- **Replay** holds the latest weights, without trading, through named past episodes.
- **Shock** moves the assets you name and gives the others their conditional expectation
  from the covariance matrix. Correlations often rise in real crises, so it can understate
  losses.
- **After inflation** means each period's return divided by that period's rise in US consumer
  prices. With `--real`, simulated contributions also keep their buying power.
- **Simulation** resamples blocks of the strategy's own backtest returns. It cannot
  produce a decade worse than its history allows, so read the lower band as optimistic.

## Known limits

- Two small universes. Four assets and eight currencies say little about larger ones. The
  experiment goes up to 50 assets, but on simulated data.
- The assets were chosen today, knowing that they survived.
- Costs are proportional. There is no market impact, tax or fund fee.
- Settings such as the 120-month lookback were set once and not tuned. The
  settings grid shows how much other choices matter.

## References

- Acerbi, C. and Szekely, B. (2014). Backtesting expected shortfall. *Risk*.
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*.
- Diebold, F. and Mariano, R. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*.
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*.
- López de Prado, M. (2016). Building diversified portfolios that outperform out of sample. *Journal of Portfolio Management*.
- Politis, D. and Romano, J. (1994). The stationary bootstrap. *Journal of the American Statistical Association*.
- Rockafellar, R. T. and Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*.
- Romano, J. and Wolf, M. (2005). Stepwise multiple testing as formalized data snooping. *Econometrica*.
- Spinu, F. (2013). An algorithm for computing risk parity weights. SSRN.
- Working, H. (1960). Note on the correlation of first differences of averages in a random chain. *Econometrica*.
