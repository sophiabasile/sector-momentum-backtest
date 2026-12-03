"""Unit tests for the generalised momentum signal in src/signals.py."""

import pandas as pd
import pytest

from src.signals import momentum, momentum_12_1


def monthly_prices(n=14):
    """One asset whose month-end price is 100, 101, 102, ... (easy to check)."""
    idx = pd.date_range("2020-01-31", periods=n, freq="ME")
    return pd.DataFrame({"XLK": [100.0 + i for i in range(n)]}, index=idx)


def test_lookback_3_skip_1_uses_prices_t1_and_t3():
    # At the last date (price 113): price[t-1] = 112, price[t-3] = 110.
    mom = momentum(monthly_prices(), lookback=3, skip=1)
    assert mom["XLK"].iloc[-1] == pytest.approx(112 / 110 - 1)
    # Needs 3 prior months: the first 3 rows have no signal.
    assert mom["XLK"].iloc[:3].isna().all()
    assert mom["XLK"].iloc[3:].notna().all()


def test_12_1_is_the_lookback_12_case():
    prices = monthly_prices()
    pd.testing.assert_frame_equal(momentum_12_1(prices), momentum(prices, 12, 1))


def test_skip_must_be_shorter_than_lookback():
    with pytest.raises(ValueError):
        momentum(monthly_prices(), lookback=1, skip=1)
