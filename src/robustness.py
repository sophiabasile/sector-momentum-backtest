"""Robustness checks: does the result survive changes to period and parameters?

Every function here only wires together existing pieces: signals.momentum
and top_n_weights build the weights, backtest.run_backtest turns them into
returns, and metrics.summary computes the numbers. No finance logic is
re-implemented, so a robustness table can never disagree with the main
results because of a second, slightly different formula.
"""

import pandas as pd

from . import metrics
from .backtest import DEFAULT_COST_BPS, run_backtest
from .data import BENCHMARK_TICKER
from .signals import TOP_N, momentum, month_end_prices, top_n_weights

STRATEGY = "Strategy (net)"  # column name used by metrics.summary
METRICS = ["CAGR", "Ann. volatility", "Sharpe", "Max drawdown", "Annual turnover"]
OUT_OF_SAMPLE_START = "2018-01-01"


def build_backtest(
    prices: pd.DataFrame,
    lookback: int = 12,
    top_n: int = TOP_N,
    cost_bps: float = DEFAULT_COST_BPS,
) -> pd.DataFrame:
    """Full pipeline for one parameter set: prices -> signal -> weights -> backtest.

    The defaults (12-1 momentum, top 3, 10 bps) reproduce the main backtest
    in the notebook exactly. The 1-month skip is always kept.
    """
    signal = momentum(month_end_prices(prices), lookback=lookback, skip=1)
    return run_backtest(prices, top_n_weights(signal, n=top_n), cost_bps=cost_bps)


def performance(backtest: pd.DataFrame) -> pd.DataFrame:
    """The five headline metrics for strategy (net of costs) and SPY.

    A thin selection from metrics.summary: rows are 'Strategy (net)' and
    SPY, columns are CAGR, volatility, Sharpe, max drawdown, turnover.
    SPY is buy-and-hold, so its turnover is NaN.
    """
    table = metrics.summary(backtest).loc[METRICS, [STRATEGY, BENCHMARK_TICKER]]
    return table.T.astype(float)


def in_vs_out_of_sample(
    prices: pd.DataFrame, split: str = OUT_OF_SAMPLE_START
) -> pd.DataFrame:
    """Metrics before vs after `split`, for strategy and SPY.

    Why we backtest the FULL history once and then slice the daily results,
    instead of re-running on prices from 2018 onward: 12-1 momentum needs
    12 months of prices before its first signal. Starting the data in 2018
    would leave the strategy in cash until early 2019 and lose a year of the
    out-of-sample period. Slicing keeps the out-of-sample period invested
    from day one, with its January 2018 holdings chosen from 2017 prices.
    That is not look-ahead: those prices were known before 2018 began.

    The slice is clean at the boundary: returns and turnover are daily rows,
    and the first out-of-sample row is the trade that the Dec 2017 signal
    caused, so its cost belongs to (and is charged in) the out-of-sample period.
    The in-sample period starts when the strategy first holds positions
    (Feb 2006: 2005 is used up building the first 12-month signal).
    """
    bt = build_backtest(prices)
    split_ts = pd.Timestamp(split)
    periods = {
        "In-sample": bt.loc[bt.index < split_ts],
        "Out-of-sample": bt.loc[bt.index >= split_ts],
    }
    tables = {
        f"{name} ({part.index[0]:%Y-%m}..{part.index[-1]:%Y-%m})": performance(part)
        for name, part in periods.items()
    }
    return pd.concat(tables, names=["Period", "Series"])


def _common_start(backtests: dict) -> dict:
    """Trim every backtest to the latest start date among them.

    Variants start investing on different dates (a 3-month lookback can
    trade 9 months before a 12-month one). Comparing CAGR over different
    windows would mix up the parameter's effect with the period's effect,
    so every variant is measured over the same days.
    """
    start = max(bt.index[0] for bt in backtests.values())
    return {key: bt.loc[start:] for key, bt in backtests.items()}


def _sensitivity_table(backtests: dict, label: str) -> pd.DataFrame:
    """One row of strategy (net) metrics per parameter value, on common dates."""
    rows = {
        key: performance(bt).loc[STRATEGY]
        for key, bt in _common_start(backtests).items()
    }
    table = pd.DataFrame(rows).T
    table.index.name = label
    return table


def lookback_sensitivity(prices: pd.DataFrame, lookbacks=(3, 6, 9, 12)) -> pd.DataFrame:
    """Strategy metrics for each momentum lookback (months), all with a 1-month skip."""
    backtests = {lb: build_backtest(prices, lookback=lb) for lb in lookbacks}
    return _sensitivity_table(backtests, "Lookback (months)")


def top_n_sensitivity(prices: pd.DataFrame, top_ns=(1, 2, 3, 4, 5)) -> pd.DataFrame:
    """Strategy metrics when holding the top 1, 2, ... sectors, equal weight."""
    backtests = {n: build_backtest(prices, top_n=n) for n in top_ns}
    return _sensitivity_table(backtests, "Top N")


def cost_sensitivity(prices: pd.DataFrame, costs_bps=(0, 5, 10, 25, 50)) -> pd.DataFrame:
    """Strategy metrics at different transaction costs (bps per unit of turnover).

    Trades are identical at every cost level, so turnover is constant down
    the table; only returns change. The 0 bps row equals gross performance.
    """
    backtests = {c: build_backtest(prices, cost_bps=c) for c in costs_bps}
    return _sensitivity_table(backtests, "Cost (bps)")


def rolling_sharpe(backtest: pd.DataFrame, years: int = 3) -> pd.DataFrame:
    """Rolling Sharpe ratio over a trailing window, for strategy and SPY.

    Each value is metrics.sharpe_ratio applied to the previous
    years x 252 daily returns (0% risk-free). The first value appears once
    a full window is available, so the series starts `years` after the
    backtest does. It shows whether the edge is steady or concentrated in
    a few periods, which a single full-sample Sharpe hides.
    """
    window = years * metrics.TRADING_DAYS
    returns = backtest[["net_return", "benchmark_return"]]
    rolled = returns.rolling(window).apply(metrics.sharpe_ratio, raw=True)
    rolled.columns = [STRATEGY, BENCHMARK_TICKER]
    return rolled.dropna()
