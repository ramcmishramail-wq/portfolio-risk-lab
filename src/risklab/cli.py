"""Command line interface: `risklab <command>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from risklab import __version__, simulate, stress, var
from risklab.backtest import walk_forward
from risklab.covariance import ESTIMATORS
from risklab.data import BUNDLED, DataError, Dataset, load_csv, load_dataset
from risklab.metrics import sharpe_difference
from risklab.optimize import (
    STRATEGIES,
    SUPPORTS_BOUNDS,
    Bounds,
    OptimizationError,
    make_strategy,
    risk_contributions,
)


def _percent(value: float, digits: int = 1) -> str:
    return "n/a" if pd.isna(value) else f"{value * 100:.{digits}f}%"


def _print_table(rows: list[list[str]], heads: list[str]) -> None:
    widths = [max(len(r[i]) for r in [heads, *rows]) for i in range(len(heads))]
    for row in [heads, ["-" * w for w in widths], *rows]:
        cells = [
            row[0].ljust(widths[0]),
            *(c.rjust(w) for c, w in zip(row[1:], widths[1:], strict=True)),
        ]
        print("  ".join(cells).rstrip())


def _dataset(args: argparse.Namespace) -> Dataset:
    if args.prices:
        return load_csv(args.prices, risk_free=args.risk_free)
    return load_dataset(args.dataset)


def _bounds(args: argparse.Namespace) -> Bounds:
    return Bounds(args.min_weight, args.max_weight)


def _strategy_returns(args: argparse.Namespace, data: Dataset) -> pd.Series:
    strategy = make_strategy(args.strategy, cov=args.cov, bounds=_bounds(args))
    result = walk_forward(
        data,
        strategy,
        lookback=args.lookback,
        rebalance_every=args.rebalance_every,
        cost_bps=args.cost_bps,
    )
    return result.returns


def _latest_weights(args: argparse.Namespace, data: Dataset) -> tuple[pd.Series, pd.DataFrame]:
    window = args.lookback or data.lookback
    if len(data.returns) < window:
        raise DataError(
            f"The data has {len(data.returns)} periods, fewer than the {window} needed."
        )
    history = data.returns.iloc[-window:]
    strategy = make_strategy(args.strategy, cov=args.cov, bounds=_bounds(args))
    weights = strategy(history, float(data.risk_free.iloc[-window:].mean()))
    return weights, ESTIMATORS[args.cov](history)


def cmd_datasets(args: argparse.Namespace) -> None:
    for name in BUNDLED:
        data = load_dataset(name)
        index = data.prices.index
        print(f"{name}\n  {data.description}")
        print(f"  {len(index)} rows, {index[0].date()} to {index[-1].date()}")
        for caveat in data.caveats:
            print(f"  - {caveat}")


def cmd_optimize(args: argparse.Namespace) -> None:
    data = _dataset(args)
    weights, cov = _latest_weights(args, data)
    share = risk_contributions(weights, cov)
    volatility = float((weights @ cov @ weights * data.periods_per_year) ** 0.5)
    print(f"{STRATEGIES[args.strategy]}, using data to {data.prices.index[-1].date()}\n")
    _print_table(
        [[a, _percent(weights[a]), _percent(share[a])] for a in weights.index],
        ["Asset", "Weight", "Share of risk"],
    )
    print(f"\nEstimated volatility: {_percent(volatility)} a year")


def cmd_backtest(args: argparse.Namespace) -> None:
    data = _dataset(args)
    names = list(STRATEGIES) if args.strategy == "all" else ["equal-weight", args.strategy]
    options = {
        "lookback": args.lookback,
        "rebalance_every": args.rebalance_every,
        "cost_bps": args.cost_bps,
    }
    results = {}
    for name in dict.fromkeys(names):
        bounds = _bounds(args) if name in SUPPORTS_BOUNDS or name == args.strategy else Bounds()
        if name == "equal-weight":
            bounds = Bounds()
        results[name] = walk_forward(
            data, make_strategy(name, cov=args.cov, bounds=bounds), **options
        )
    base = results["equal-weight"]
    print(
        f"{data.name}: {base.returns.index[0].date()} to {base.returns.index[-1].date()}, "
        f"{len(base.returns)} periods, {args.cost_bps:g} bps per trade\n"
    )
    rows = []
    for name, result in results.items():
        s = result.summary()
        if name == "equal-weight":
            versus = "benchmark"
        else:
            gap, low, high = sharpe_difference(
                result.returns, base.returns, base.risk_free, base.periods_per_year
            )
            versus = f"{gap:+.2f} ({low:+.2f} to {high:+.2f})"
        rows.append(
            [
                STRATEGIES[name],
                _percent(s["annual_return"]),
                _percent(s["annual_volatility"]),
                f"{s['sharpe']:.2f}",
                _percent(s["max_drawdown"]),
                _percent(s["annual_turnover"], 0),
                versus,
            ]
        )
    _print_table(
        rows,
        ["Strategy", "Return", "Vol", "Sharpe", "Max DD", "Turnover", "Sharpe vs equal wt"],
    )
    print("\nThe range is a 95% bootstrap interval. If it includes zero, the gap may be luck.")


def cmd_var(args: argparse.Namespace) -> None:
    data = _dataset(args)
    returns = _strategy_returns(args, data)
    window = args.window or min(data.lookback, len(returns) // 2)
    table = var.compare(returns, level=args.level, window=window)
    first = table.iloc[0]
    print(
        f"{STRATEGIES[args.strategy]}, one-period {args.level:.1%} VaR, "
        f"{first['periods']} forecasts, {first['expected']:.1f} breaches expected\n"
    )
    _print_table(
        [
            [
                var.MODELS[str(name)][0],
                str(r["breaches"]),
                _percent(r["breach_rate"], 2),
                f"{r['kupiec_p']:.3f}",
                f"{r['independence_p']:.3f}",
                f"{r['es_statistic']:+.2f}",
                str(r["zone"]),
            ]
            for name, r in table.iterrows()
        ],
        ["Model", "Breaches", "Rate", "Kupiec p", "Independence p", "ES test", "Zone"],
    )
    print(
        "\nBest quantile loss first. A p-value below 0.05 is evidence against the model."
        "\nES test: expect 0; below -0.70 means tail losses were larger than forecast."
    )


def _parse_shock(text: str) -> tuple[str, float]:
    name, separator, size = text.rpartition("=")
    try:
        if not separator or not name:
            raise ValueError
        value = float(size.rstrip("%")) / 100 if size.endswith("%") else float(size)
        if not -1 <= value < 10:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError(
            f'{text!r} is not a shock. Write it like "Gold=-20%" or "Gold=-0.2".'
        ) from None
    return name, value


def cmd_stress(args: argparse.Namespace) -> None:
    data = _dataset(args)
    weights, cov = _latest_weights(args, data)
    print(
        f"{STRATEGIES[args.strategy]} weights: "
        + ", ".join(f"{a} {_percent(w)}" for a, w in weights.items())
    )
    if args.shock:
        table = stress.shock(weights, cov, dict(args.shock))
        print()
        _print_table(
            [
                [
                    str(a) + (" (given)" if r["shocked"] else ""),
                    _percent(r["weight"]),
                    _percent(r["move"]),
                    _percent(r["contribution"], 2),
                ]
                for a, r in table.iterrows()
            ],
            ["Asset", "Weight", "Move", "Effect"],
        )
        print(f"\nPortfolio: {_percent(table['contribution'].sum(), 2)}")
        return
    replayed = stress.replay(data, weights)
    if replayed.empty:
        raise DataError(
            "Named past crises exist only for the bundled datasets. "
            'Use --shock "ASSET=-20%" with your own prices.'
        )
    print()
    _print_table(
        [
            [str(n), str(r["start"].date()), str(r["end"].date()), _percent(r["portfolio"])]
            for n, r in replayed.iterrows()
        ],
        ["Episode", "From", "To", "Portfolio"],
    )


def cmd_simulate(args: argparse.Namespace) -> None:
    data = _dataset(args)
    returns = _strategy_returns(args, data)
    ppy = data.periods_per_year
    result = simulate.project(
        returns,
        periods=round(args.years * ppy),
        start=args.start,
        contribution=args.contribution,
        paths=args.paths,
        mean_block=max(ppy / 12, 6),
        seed=args.seed,
    )
    final = result.quantiles().iloc[-1]
    print(
        f"{STRATEGIES[args.strategy]}, {args.years:g} years, {args.paths:,} simulated paths\n"
        f"Start {args.start:,.0f}, then {args.contribution:+,.0f} each period "
        f"({result.paid_in[-1]:,.0f} net paid in)\n"
    )
    _print_table(
        [[f"{level:.0%}", f"{value:,.0f}"] for level, value in final.items()],
        ["Percentile", "Final value"],
    )
    if args.goal is not None:
        print(f"\nChance of reaching {args.goal:,.0f}: {result.chance_of(args.goal):.0%}")
    if args.contribution < 0:
        print(f"\nChance the money runs out: {result.chance_of_ruin:.0%}")


def cmd_report(args: argparse.Namespace) -> None:
    from risklab.report import build_report

    data = _dataset(args)
    html = build_report(data, cov=args.cov, cost_bps=args.cost_bps, var_level=args.level)
    args.output.write_text(html, encoding="utf-8")
    print(f"Wrote {args.output} ({len(html) / 1e6:.1f} MB)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="risklab", description="Portfolio optimisation, backtesting and risk models."
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    source = argparse.ArgumentParser(add_help=False)
    group = source.add_argument_group("data")
    either = group.add_mutually_exclusive_group()
    either.add_argument("--dataset", default="multi-asset", choices=list(BUNDLED))
    either.add_argument("--prices", type=Path, help="CSV: dates, then one asset per column")
    group.add_argument(
        "--risk-free", type=float, default=0.0, help="annual rate for --prices, such as 0.04"
    )
    group.add_argument("--cov", default="ledoit-wolf", choices=list(ESTIMATORS))
    group.add_argument("--cost-bps", type=float, default=10.0, help="cost per unit traded")

    def portfolio(default: str, *extra: str) -> argparse.ArgumentParser:
        parent = argparse.ArgumentParser(add_help=False)
        options = parent.add_argument_group("portfolio")
        options.add_argument("--strategy", default=default, choices=[*STRATEGIES, *extra])
        options.add_argument("--min-weight", type=float, default=0.0)
        options.add_argument("--max-weight", type=float, default=1.0)
        options.add_argument("--lookback", type=int, help="periods used to choose weights")
        options.add_argument("--rebalance-every", type=int, help="periods between rebalances")
        return parent

    one = portfolio("risk-parity")

    commands.add_parser("datasets", help="describe the bundled data").set_defaults(run=cmd_datasets)
    sub = commands.add_parser("optimize", parents=[source, one], help="weights to hold now")
    sub.set_defaults(run=cmd_optimize)
    sub = commands.add_parser(
        "backtest", parents=[source, portfolio("all", "all")], help="walk-forward comparison"
    )
    sub.set_defaults(run=cmd_backtest)
    sub = commands.add_parser("var", parents=[source, one], help="forecast VaR and test the models")
    sub.add_argument("--level", type=float, default=0.95)
    sub.add_argument("--window", type=int, help="periods used for each forecast")
    sub.set_defaults(run=cmd_var)
    sub = commands.add_parser("stress", parents=[source, one], help="past crises or your own shock")
    sub.add_argument("--shock", type=_parse_shock, action="append", metavar="ASSET=MOVE")
    sub.set_defaults(run=cmd_stress)
    sub = commands.add_parser("simulate", parents=[source, one], help="range of possible futures")
    sub.add_argument("--years", type=float, default=10)
    sub.add_argument("--start", type=float, default=10_000)
    sub.add_argument("--contribution", type=float, default=0, help="per period; negative to spend")
    sub.add_argument("--goal", type=float)
    sub.add_argument("--paths", type=int, default=5000)
    sub.add_argument("--seed", type=int, default=0)
    sub.set_defaults(run=cmd_simulate)
    sub = commands.add_parser("report", parents=[source], help="write the interactive HTML report")
    sub.add_argument("--level", type=float, default=0.95, help="VaR level")
    sub.add_argument("-o", "--output", type=Path, default=Path("report.html"))
    sub.set_defaults(run=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (DataError, OptimizationError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
