"""Unit tests for src/robustness.py."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import run_backtest
from src.robustness import build_backtest
from src.signals import momentum, momentum_12_1, month_end_prices, top_n_weights


@pytest.fixture
def prices():
    """Two years of synthetic daily prices: 5 sectors plus SPY.

    Random daily returns (fixed seed, so the test is repeatable), with a
    different drift per sector so the momentum ranking changes over time.
    """
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", "2021-12-31")
    tickers = ["XLK", "XLF", "XLE", "XLV", "XLU", "SPY"]
    drift = np.array([0.0008, 0.0004, -0.0002, 0.0003, 0.0001, 0.0004])
    returns = rng.normal(drift, 0.01, size=(len(dates), len(tickers)))
    return pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=dates, columns=tickers)


def test_defaults_match_main_pipeline(prices):
    """With defaults, build_backtest is the exact pipeline the notebook runs."""
    expected = run_backtest(prices, top_n_weights(momentum_12_1(month_end_prices(prices))))
    pd.testing.assert_frame_equal(build_backtest(prices), expected)


def test_parameters_are_passed_through(prices):
    """Non-default lookback, top_n and cost reach the signal, weights and backtest.

    Without this test, a build_backtest that ignored its arguments would
    still pass the defaults test above.
    """
    signal = momentum(month_end_prices(prices), lookback=6, skip=1)
    expected = run_backtest(prices, top_n_weights(signal, n=2), cost_bps=25)
    result = build_backtest(prices, lookback=6, top_n=2, cost_bps=25)
    pd.testing.assert_frame_equal(result, expected)
    # Sanity check that the variant really differs from the default.
    assert not result["net_return"].equals(build_backtest(prices)["net_return"])
