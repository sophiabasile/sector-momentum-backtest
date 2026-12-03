"""Cross-sectional 12-1 momentum signal for the sector ETFs."""

import pandas as pd

from .data import BENCHMARK_TICKER

TOP_N = 3


def month_end_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Return the price on the last *trading* day of each month.

    We keep real trading dates (e.g. 2024-03-28, not 2024-03-31) so the
    backtest can later line signal dates up exactly with daily returns.
    """
    month = prices.index.to_period("M")
    return prices.groupby(month).tail(1)


def momentum_12_1(monthly: pd.DataFrame) -> pd.DataFrame:
    """Trailing 12-month return, skipping the most recent month.

    At month-end t this is price[t-1] / price[t-12] - 1, i.e. the compounded
    return of months t-11 through t-1 (11 monthly returns). Month t itself is
    skipped. This is the standard academic definition (Jegadeesh-Titman;
    Fama-French "prior 2-12"): look back 12 months, drop the latest one.

    Example: at t = Dec 2015 the window runs from the Dec 2014 month-end
    price to the Nov 2015 month-end price, covering Jan-Nov 2015.

    The most recent month is skipped because single-month returns tend to
    reverse (short-term reversal), which would weaken the momentum signal.

    Late-starting ETFs (XLRE from Oct 2015, XLC from Jun 2018) have NaN
    prices before they launched. We deliberately do NOT fill those gaps:
    plain division spreads NaN, so an ETF's momentum stays NaN until it has
    a real price at both t-12 and t-1. That is our "enough history" rule,
    and it comes from the data itself instead of a hand-coded launch date.
    """
    return momentum(monthly, lookback=12, skip=1)


def momentum(monthly: pd.DataFrame, lookback: int = 12, skip: int = 1) -> pd.DataFrame:
    """Trailing return from `lookback` months ago to `skip` months ago.

    At month-end t: price[t-skip] / price[t-lookback] - 1. The same
    convention as 12-1 above, so "6-1" is price[t-1] / price[t-6] - 1,
    i.e. 5 monthly returns (months t-5 .. t-1). Used by the robustness
    checks to vary the lookback; momentum_12_1 is the lookback=12 case.
    """
    if not 0 <= skip < lookback:
        raise ValueError(f"Need 0 <= skip < lookback, got skip={skip}, lookback={lookback}")
    return monthly.shift(skip) / monthly.shift(lookback) - 1


def top_n_weights(momentum: pd.DataFrame, n: int = TOP_N) -> pd.DataFrame:
    """Equal-weight the n sectors with the highest momentum at each date.

    Ranking only the ETFs with enough history: rank() with its default
    na_option="keep" leaves NaN momentum as NaN rank, so a sector without a
    full 12-1 window is simply left out of that month's ranking. Before
    XLRE and XLC had a year of data, the top 3 were chosen from the 9
    sectors that existed. They join automatically once eligible.
    Why not fill instead: forward- or back-filling prices would invent
    returns that never happened, and dropping the early rows would cut
    10+ years (including 2008) from the backtest.

    method="first" breaks exact ties by column order so we always hold
    exactly n names. Dates with fewer than n eligible sectors (the first
    year of data) get zero weight everywhere, meaning we hold no position.

    SPY is the benchmark, not an investable sector, so it is dropped before
    ranking even if the caller passes momentum for every column in prices.

    These weights are dated at the SIGNAL date. They must be shifted
    forward before trading (done in backtest.py) so a signal computed at
    t only earns returns from t+1 onward.
    """
    momentum = momentum.drop(columns=BENCHMARK_TICKER, errors="ignore")
    ranks = momentum.rank(axis=1, ascending=False, method="first")
    eligible = momentum.notna().sum(axis=1)
    selected = (ranks <= n).astype(float)
    # Zero out whole rows where fewer than n sectors are eligible.
    selected = selected.mul(eligible >= n, axis=0)
    return selected / n
