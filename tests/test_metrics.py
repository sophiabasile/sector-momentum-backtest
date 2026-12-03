"""Unit tests for src/metrics.py.

Every series is tiny and the expected value is worked out in a comment, so
each test can be checked by hand. Small periods_per_year values (1, 2, 4)
keep the annualisation arithmetic simple.
"""

import numpy as np
import pandas as pd
import pytest

from src import metrics


def series(values, start="2024-01-01"):
    """Daily-dated Series from a list of returns."""
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D"))


# --- CAGR -------------------------------------------------------------------

def test_cagr_two_years():
    # 4 periods at 2 per year = 2 years. $1 -> 1.21 -> CAGR = sqrt(1.21) - 1 = 10%.
    r = series([0.21, 0.0, 0.0, 0.0])
    assert metrics.cagr(r, periods_per_year=2) == pytest.approx(0.10)


def test_cagr_one_year_equals_total_return():
    # Exactly one year: CAGR is just the total return. 1.1 * 1.1 = 1.21 -> 21%.
    r = series([0.10, 0.10])
    assert metrics.cagr(r, periods_per_year=2) == pytest.approx(0.21)


# --- Volatility -------------------------------------------------------------

def test_annualized_volatility():
    # Returns +2%, 0%, -2%: mean 0, squared deviations sum to 0.0008.
    # Sample variance = 0.0008 / (3 - 1) = 0.0004 -> std 0.02.
    # Annualised with 4 periods/yr: 0.02 * sqrt(4) = 0.04.
    r = series([0.02, 0.0, -0.02])
    assert metrics.annualized_volatility(r, periods_per_year=4) == pytest.approx(0.04)


def test_constant_returns_have_zero_volatility():
    r = series([0.01, 0.01, 0.01])
    assert metrics.annualized_volatility(r) == pytest.approx(0.0)


# --- Sharpe -----------------------------------------------------------------

def test_sharpe_zero_risk_free():
    # Returns 3%, 2%, 1%: mean 0.02. Squared deviations: 0.0001 + 0 + 0.0001.
    # Sample variance = 0.0002 / (3 - 1) = 0.0001 -> std 0.01.
    # Sharpe = 0.02 / 0.01 * sqrt(4) = 4.
    r = series([0.03, 0.02, 0.01])
    assert metrics.sharpe_ratio(r, periods_per_year=4) == pytest.approx(4.0)


def test_sharpe_with_risk_free():
    # Annual rf 4% at 4 periods/yr = 1% per period. Excess mean = 0.02 - 0.01.
    # Std unchanged (subtracting a constant). Sharpe = 0.01 / 0.01 * 2 = 2.
    r = series([0.03, 0.02, 0.01])
    assert metrics.sharpe_ratio(r, risk_free=0.04, periods_per_year=4) == pytest.approx(2.0)


# --- Max drawdown -----------------------------------------------------------

def test_max_drawdown_picks_deepest_and_dates():
    # Equity: 1.25, 1.00, 1.50, 0.75, 1.20
    # Drawdown 1: 1.25 -> 1.00 = -20% (day 0 -> day 1)
    # Drawdown 2: 1.50 -> 0.75 = -50% (day 2 -> day 3)  <- the max
    r = series([0.25, -0.20, 0.50, -0.50, 0.60])
    dd = metrics.max_drawdown(r)
    assert dd.max_drawdown == pytest.approx(-0.50)
    assert dd.peak == r.index[2]
    assert dd.trough == r.index[3]


def test_max_drawdown_counts_loss_from_starting_capital():
    # Equity 0.90, 0.81: never above the starting $1, so the drawdown is
    # measured from 1.0. 0.81 / 1.0 - 1 = -19%. Peak falls back to day 0.
    r = series([-0.10, -0.10])
    dd = metrics.max_drawdown(r)
    assert dd.max_drawdown == pytest.approx(-0.19)
    assert dd.peak == r.index[0]
    assert dd.trough == r.index[1]


def test_max_drawdown_zero_when_only_rising():
    r = series([0.01, 0.02, 0.03])
    assert metrics.max_drawdown(r).max_drawdown == 0.0


# --- Calmar -----------------------------------------------------------------

def test_calmar_ratio():
    # 1 period per year. Equity 1.80, 1.44.
    # CAGR = sqrt(1.44) - 1 = 20%. Max drawdown 1.80 -> 1.44 = -20%.
    # Calmar = 0.20 / 0.20 = 1.
    r = series([0.80, -0.20])
    assert metrics.calmar_ratio(r, periods_per_year=1) == pytest.approx(1.0)


def test_calmar_nan_without_drawdown():
    r = series([0.01, 0.01])
    assert np.isnan(metrics.calmar_ratio(r))


# --- Turnover ---------------------------------------------------------------

def test_annual_turnover():
    # 8 periods at 4/yr = 2 years. Total traded = 1.0 (initial buy) + 0.5 = 1.5.
    # Per year: 1.5 / 2 = 0.75.
    to = series([1.0, 0, 0, 0, 0.5, 0, 0, 0])
    assert metrics.annual_turnover(to, periods_per_year=4) == pytest.approx(0.75)


# --- Hit rate ---------------------------------------------------------------

def hit_rate_fixture():
    idx = pd.to_datetime(["2024-01-15", "2024-01-16", "2024-02-15", "2024-03-15"])
    strat = pd.Series([0.01, 0.01, 0.02, 0.00], index=idx)
    bench = pd.Series([0.03, 0.00, 0.01, -0.01], index=idx)
    return strat, bench


def test_monthly_returns_compound_within_month():
    # January strategy: 1.01 * 1.01 - 1 = 2.01%.
    strat, _ = hit_rate_fixture()
    monthly = metrics.monthly_returns(strat)
    assert len(monthly) == 3
    assert monthly.iloc[0] == pytest.approx(0.0201)


def test_hit_rate():
    # Jan: 2.01% vs 3.00% -> miss. Feb: 2% vs 1% -> hit. Mar: 0% vs -1% -> hit.
    # Hit rate = 2 / 3.
    strat, bench = hit_rate_fixture()
    assert metrics.hit_rate(strat, bench) == pytest.approx(2 / 3)


def test_hit_rate_ties_are_misses():
    r = series([0.01, 0.02])
    assert metrics.hit_rate(r, r) == 0.0


def test_annual_returns_compound_within_year():
    # 2023: 1.10 * 1.10 - 1 = 21%. 2024: -5%.
    idx = pd.to_datetime(["2023-03-01", "2023-09-01", "2024-06-01"])
    yearly = metrics.annual_returns(pd.Series([0.10, 0.10, -0.05], index=idx))
    assert list(yearly.index) == [2023, 2024]
    assert yearly.loc[2023] == pytest.approx(0.21)
    assert yearly.loc[2024] == pytest.approx(-0.05)


def test_drawdown_series():
    # Equity 1.25, 1.00, 1.50: drawdowns 0, 1.00/1.25 - 1 = -20%, 0.
    r = series([0.25, -0.20, 0.50])
    assert list(metrics.drawdown_series(r)) == pytest.approx([0.0, -0.20, 0.0])


# --- Summary ----------------------------------------------------------------

def test_summary_table():
    # Same trades and gross returns as SPY, minus a 0.1% cost on day 0.
    gross = series([0.25, -0.20, 0.50, -0.50, 0.60])
    cost = series([0.001, 0, 0, 0, 0])
    bt = pd.DataFrame(
        {
            "gross_return": gross,
            "turnover": series([1.0, 0, 0, 0, 0]),
            "transaction_cost": cost,
            "net_return": gross - cost,
            "benchmark_return": series([0.01, 0.0, 0.01, 0.0, 0.01]),
        }
    )
    table = metrics.summary(bt)

    assert list(table.columns) == ["Strategy (gross)", "Strategy (net)", "SPY"]
    # Each cell matches the standalone function.
    assert table.loc["CAGR", "Strategy (gross)"] == pytest.approx(metrics.cagr(gross))
    assert table.loc["Max drawdown", "Strategy (gross)"] == pytest.approx(-0.50)
    # Costs lower net growth; turnover is the same for gross and net.
    assert table.loc["CAGR", "Strategy (net)"] < table.loc["CAGR", "Strategy (gross)"]
    assert table.loc["Annual turnover", "Strategy (net)"] == pytest.approx(252 / 5)
    # Buy-and-hold benchmark has no turnover or hit rate vs itself.
    assert np.isnan(table.loc["Annual turnover", "SPY"])
    assert np.isnan(table.loc["Monthly hit rate vs SPY", "SPY"])
