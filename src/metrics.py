"""Performance metrics for daily return series.

Every function takes simple (not log) periodic returns, e.g. 0.01 = +1%.
periods_per_year defaults to 252 trading days; tests pass smaller values
so the arithmetic can be checked by hand.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from .data import BENCHMARK_TICKER

TRADING_DAYS = 252


def _years(returns: pd.Series, periods_per_year: int) -> float:
    """Length of the sample in years, counted in return periods.

    We count observations rather than calendar days: 252 daily returns is
    one year. This matches how vol and Sharpe are annualised below.
    """
    return len(returns) / periods_per_year


def equity_curve(returns: pd.Series) -> pd.Series:
    """Growth of $1: equity_t = product of (1 + r) up to and including t.

    Compounding means each period's return applies to everything earned so
    far, so +10% then -10% ends at 1.1 * 0.9 = 0.99, not 1.00.
    """
    return (1 + returns).cumprod()


def cagr(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate.

    ending_value = product of (1 + r) over all periods  (growth of $1)
    CAGR = ending_value ** (1 / years) - 1

    It is the constant yearly return that turns $1 into ending_value over
    the same number of years. Example: $1 -> $1.21 in 2 years is 10%/yr,
    because 1.10 * 1.10 = 1.21.
    """
    ending_value = equity_curve(returns).iloc[-1]
    return ending_value ** (1 / _years(returns, periods_per_year)) - 1


def annualized_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised standard deviation of returns.

    vol = std(r) * sqrt(periods_per_year)

    std uses ddof=1 (sample standard deviation). The sqrt scaling assumes
    returns are independent from period to period: variance then adds up
    over time, so yearly variance = 252 x daily variance, and taking the
    square root gives yearly std = sqrt(252) x daily std.
    """
    return returns.std(ddof=1) * np.sqrt(periods_per_year)


def sharpe_ratio(
    returns: pd.Series,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualised Sharpe ratio: excess return per unit of volatility.

    risk_free is an ANNUAL rate (e.g. 0.04 = 4%). It is converted to a
    per-period rate by simple division: rf_period = risk_free / periods_per_year.

    excess = r - rf_period
    Sharpe = mean(excess) / std(excess) * sqrt(periods_per_year)

    The mean scales with time (x 252) and the std with sqrt(time)
    (x sqrt(252)), so their ratio scales by 252 / sqrt(252) = sqrt(252).
    Note this uses the ARITHMETIC mean return, so it is not the same as
    CAGR / vol: volatile series have a lower CAGR than mean return.
    """
    excess = returns - risk_free / periods_per_year
    return excess.mean() / excess.std(ddof=1) * np.sqrt(periods_per_year)


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Percentage below the previous high, on every date.

    high_water_mark_t = max(1, highest equity so far)
    drawdown_t = equity_t / high_water_mark_t - 1   (0 at a new high, else < 0)

    The high-water mark starts at 1 (the starting capital), so a loss on
    the very first day already counts as a drawdown.
    """
    equity = equity_curve(returns)
    high_water_mark = equity.cummax().clip(lower=1.0)
    return equity / high_water_mark - 1


class Drawdown(NamedTuple):
    """Largest peak-to-trough loss, and when it happened."""

    max_drawdown: float  # negative number, e.g. -0.35 = a 35% loss
    peak: pd.Timestamp
    trough: pd.Timestamp


def max_drawdown(returns: pd.Series) -> Drawdown:
    """Largest fall from a previous high in the growth-of-$1 curve.

    max drawdown = the most negative value of drawdown_series (see there).

    trough = date of the worst drawdown.
    peak = last date before the trough where equity was at its high-water
    mark. If the peak was the starting capital itself (equity never made a
    new high before the trough), there is no such date and we return the
    first date of the series.
    """
    drawdown = drawdown_series(returns)
    trough = drawdown.idxmin()
    at_high = drawdown.loc[:trough] == 0
    peak = at_high[at_high].index[-1] if at_high.any() else returns.index[0]
    return Drawdown(drawdown.loc[trough], peak, trough)


def calmar_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """CAGR divided by the size of the maximum drawdown.

    Calmar = CAGR / |max drawdown|

    "How many years of typical growth did the worst loss cost?" Example:
    20% CAGR with a 40% max drawdown gives 0.5. Returns NaN if there was
    no drawdown at all (division by zero).
    """
    mdd = max_drawdown(returns).max_drawdown
    if mdd == 0:
        return np.nan
    return cagr(returns, periods_per_year) / abs(mdd)


def annual_turnover(turnover: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Average total weight traded per year.

    annual turnover = sum of daily turnover / years

    Input is the 'turnover' column from run_backtest: sum of |weight change|
    across assets, counting buys and sells. Swapping one of three
    equal-weight names is 1/3 sold + 1/3 bought = 0.667. So an annual
    turnover of 4.0 means trading 4x the portfolio's value per year, and at
    10 bps per unit the costs drag returns by about 4 x 0.10% = 0.40%/yr.
    """
    return turnover.sum() / _years(turnover, periods_per_year)


def monthly_returns(returns: pd.Series) -> pd.Series:
    """Compound daily returns into calendar-month returns.

    month return = product of (1 + daily r) within the month - 1
    """
    return (1 + returns).groupby(returns.index.to_period("M")).prod() - 1


def annual_returns(returns: pd.Series) -> pd.Series:
    """Compound daily returns into calendar-year returns, indexed by year.

    year return = product of (1 + daily r) within the year - 1

    The first and last years are partial if the sample starts or ends
    mid-year; they are NOT annualised.
    """
    return (1 + returns).groupby(returns.index.year).prod() - 1


def hit_rate(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Fraction of calendar months in which the strategy beat the benchmark.

    hit rate = (# months where strategy month return > benchmark month return)
               / (# months)

    Ties count as misses. Partial months at the start or end of the sample
    are included as-is, since both series cover the same days.
    """
    strat = monthly_returns(returns)
    bench = monthly_returns(benchmark_returns)
    return (strat > bench).mean()


def _metrics_for(
    returns: pd.Series,
    turnover: pd.Series | None,
    benchmark_returns: pd.Series | None,
    risk_free: float,
    periods_per_year: int,
) -> dict:
    """All metrics for one return series, as a dict (one column of summary)."""
    dd = max_drawdown(returns)
    return {
        "CAGR": cagr(returns, periods_per_year),
        "Ann. volatility": annualized_volatility(returns, periods_per_year),
        "Sharpe": sharpe_ratio(returns, risk_free, periods_per_year),
        "Max drawdown": dd.max_drawdown,
        "Drawdown peak": dd.peak,
        "Drawdown trough": dd.trough,
        "Calmar": calmar_ratio(returns, periods_per_year),
        "Annual turnover": (
            annual_turnover(turnover, periods_per_year) if turnover is not None else np.nan
        ),
        f"Monthly hit rate vs {BENCHMARK_TICKER}": (
            hit_rate(returns, benchmark_returns) if benchmark_returns is not None else np.nan
        ),
    }


def summary(
    backtest: pd.DataFrame,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> pd.DataFrame:
    """One table comparing strategy (gross and net of costs) against SPY.

    Input is the DataFrame from backtest.run_backtest. Rows are metrics,
    columns are 'Strategy (gross)', 'Strategy (net)' and the benchmark.

    Gross and net share the same trades, so their turnover is identical;
    only the returns differ, by the transaction costs. The benchmark is
    buy-and-hold, so turnover and hit rate (vs itself) are NaN.
    """
    bench = backtest["benchmark_return"]
    to = backtest["turnover"]
    columns = {
        "Strategy (gross)": _metrics_for(
            backtest["gross_return"], to, bench, risk_free, periods_per_year
        ),
        "Strategy (net)": _metrics_for(
            backtest["net_return"], to, bench, risk_free, periods_per_year
        ),
        BENCHMARK_TICKER: _metrics_for(bench, None, None, risk_free, periods_per_year),
    }
    return pd.DataFrame(columns)
