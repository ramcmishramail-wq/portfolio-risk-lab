import json
import re

import numpy as np
import pandas as pd
import pytest

from risklab.cli import main
from risklab.report import build_payload, render
from tests.conftest import make_dataset


def split(command):
    """Split on spaces, except inside the bundled asset names."""
    kept = command.replace("US stocks", "US_stocks").replace("US 10y Tr", "US_10y_Tr")
    return [part.replace("_", " ") for part in kept.split()]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("datasets", "currencies"),
        ("optimize --strategy min-variance --max-weight 0.5", "50.0%"),
        ("backtest --strategy hrp", "benchmark"),
        ("var --level 0.95", "GARCH-t"),
        ("robustness", "2000-2009"),
        ("optimize --weights US stocks=60% --weights US 10y Treasuries=40%", "60.0%"),
        ("backtest --weights Gold=100%", "Your portfolio"),
        ("simulate --years 1 --paths 50 --real", "after inflation"),
        ("experiment --assets 3 --trials 3", "really delivers"),
        ("stress", "October 1987 crash"),
        ("stress --shock Gold=-20%", "Gold (given)"),
        ("simulate --years 2 --paths 200 --goal 9000", "Chance of reaching 9,000"),
    ],
)
def test_commands_run(command, expected, capsys):
    assert main(split(command)) == 0
    assert expected in capsys.readouterr().out


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("optimize --prices missing.csv", "No such file"),
        ("optimize --max-weight 0.5", "cannot use weight limits"),
        ("optimize --strategy min-variance --max-weight 0.1", "No portfolio of 4"),
        ("stress --shock Tin=-5%", "Unknown asset: Tin"),
        ("var --level 5", "level must be"),
        ("optimize --weights Gold=50%", "add up to 50.0%"),
        ("optimize --weights Tin=100%", "Unknown asset: Tin"),
        ("simulate --dataset currencies --real", "needs consumer prices"),
    ],
)
def test_mistakes_get_one_clear_line(command, expected, capsys):
    assert main(command.split()) == 1
    error = capsys.readouterr().err
    assert expected in error and error.count("\n") == 1


def test_malformed_shock_is_a_usage_error(capsys):
    with pytest.raises(SystemExit):
        main(["stress", "--shock", "Gold"])
    assert "is not a shock" in capsys.readouterr().err


def test_own_prices_work_end_to_end(tmp_path, random_returns, capsys):
    path = tmp_path / "mine.csv"
    (100 * (1 + random_returns).cumprod()).to_csv(path)
    common = ["--prices", str(path), "--lookback", "100"]
    assert main(["backtest", *common, "--strategy", "risk-parity"]) == 0
    assert main(["stress", "--prices", str(path)]) == 1
    assert "only for the bundled datasets" in capsys.readouterr().err


def test_report_is_self_contained_and_escapes_names(random_returns):
    hostile = "</script><img src=x>"
    data = make_dataset(random_returns.rename(columns={"A": hostile}))
    page = render(build_payload(data))
    assert hostile not in page and "__PAYLOAD__" not in page
    assert not re.search(r"""(src|href)=["']?http""", page)
    embedded = re.search(r'id="data">(.*?)</script>', page, re.S).group(1)
    assert json.loads(embedded)["assets"][0] == hostile


def test_report_numbers_match_the_library(multi):
    payload = build_payload(multi)
    parity = payload["strategies"]["risk-parity"]
    growth = np.cumprod(1 + np.array(parity["returns"]))[-1]
    assert parity["growth"][-1] == pytest.approx(growth, rel=1e-3)
    assert parity["stats"]["max_drawdown"] == pytest.approx(min(parity["drawdown"]), abs=1e-4)
    limits, tail = np.array(parity["var"]), np.array(parity["returns"][-len(parity["var"]) :])
    assert len(parity["breach"]) == np.sum(tail < -limits)
    assert payload["grid"] is None
    assert 0 < parity["real_return"] < parity["stats"]["annual_return"]
    for strategy in payload["strategies"].values():
        assert pd.DataFrame(strategy["weights"]).sum(axis=1).to_numpy() == pytest.approx(
            1, abs=1e-3
        )


def test_settings_grid_covers_the_default_setting(random_returns):
    data = make_dataset(random_returns)
    grid = build_payload(data, settings_grid=True)["grid"]
    assert data.lookback in grid["lookbacks"] and data.rebalance_every in grid["rebalances"]
    size = len(grid["lookbacks"]) * len(grid["rebalances"])
    assert all(len(values) == size for values in grid["values"].values())


def test_custom_portfolio_appears_in_the_report(random_returns):
    data = make_dataset(random_returns)
    payload = build_payload(data, custom={"A": 0.6, "C": 0.4})
    mine = payload["strategies"]["custom"]
    assert mine["label"] == "Your portfolio"
    assert mine["weights"][-1] == [0.6, 0, 0.4, 0, 0]
    assert mine["adjusted_p"] is not None and payload["real"] is False


def test_report_command_uses_the_given_weights(tmp_path, random_returns):
    prices, page = tmp_path / "mine.csv", tmp_path / "report.html"
    (100 * (1 + random_returns).cumprod().iloc[:400]).to_csv(prices)
    weights = ["--weights", "A=60%", "--weights", "C=40%"]
    # A short history leaves too little to test on, which must be explained.
    assert main(["report", "--prices", str(prices), *weights, "-o", str(page)]) == 1
    (100 * (1 + random_returns).cumprod()).to_csv(prices)
    assert main(["report", "--prices", str(prices), *weights, "-o", str(page)]) == 0
    assert "Your portfolio" in page.read_text(encoding="utf-8")
