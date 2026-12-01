"""Unit tests for src/backtest.py."""

import pandas as pd
import pytest

from src.backtest import run_backtest


def test_signal_day_return_is_not_earned():
    """A weight set at the month-end close earns from the NEXT trading day.

    Wed 2024-01-31 is the month-end signal date. XLK's prices:
        Jan 30: 100
        Jan 31: 110    -> +10% on the signal day itself (must NOT be earned)
        Feb 01: 115.5  -> +5%  on the next trading day   (must be earned)
        Feb 02: 115.5  ->  0%
    The signal goes 100% into XLK at the Jan 31 close. That +10% was
    already realised before the trade could happen, so earning it would
    be look-ahead bias. Costs are set to 0 to isolate the timing.
    """
    dates = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"])
    prices = pd.DataFrame(
        {"XLK": [100.0, 110.0, 115.5, 115.5], "SPY": [100.0, 100.0, 100.0, 100.0]},
        index=dates,
    )
    target_weights = pd.DataFrame({"XLK": [1.0]}, index=pd.to_datetime(["2024-01-31"]))

    bt = run_backtest(prices, target_weights, cost_bps=0)

    # The first day with positions is Feb 1, not the Jan 31 signal date.
    assert bt.index[0] == pd.Timestamp("2024-02-01")
    assert pd.Timestamp("2024-01-31") not in bt.index
    # Feb 1 earns XLK's +5%, not the +10% from Jan 31.
    assert bt.loc["2024-02-01", "gross_return"] == pytest.approx(0.05)
    # Over the whole run, $1 grows to 1.05, not 1.10 * 1.05 = 1.155.
    assert bt["equity"].iloc[-1] == pytest.approx(1.05)
