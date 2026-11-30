"""Turn month-end target weights into daily strategy returns, net of costs."""

import pandas as pd

from .data import BENCHMARK_TICKER

DEFAULT_COST_BPS = 10.0


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns from adjusted close prices.

    Return on day d = price[d] / price[d-1] - 1, i.e. close-to-close. Because
    prices are dividend-adjusted, these are total returns.

    fill_method=None means a missing price stays a missing return. The
    alternative (forward-filling) would invent a 0% day followed by a jump,
    which hides data problems instead of surfacing them.
    """
    return prices.pct_change(fill_method=None)


def held_weights(target_weights: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily weights actually held, lagged so there is no look-ahead.

    target_weights are dated at the SIGNAL date t (a month-end close). We
    assume the trade happens at that close, so the new weights first earn
    the return of the NEXT trading day (close t -> close t+1). The return of
    day t itself (close t-1 -> close t) was already realised when the
    decision was made, so it belongs to the OLD weights.

    Steps:
    1. reindex onto every trading day; non-rebalance days become NaN.
    2. ffill: between rebalances we keep the last target weights.
       Simplification: this ignores intra-month drift. In reality a
       position that outperforms grows above 1/3 until the next rebalance.
       Holding weights constant is equivalent to rebalancing back to equal
       weight every day, for free.
    3. shift(1): THE LAG. Weights decided at close t apply from day t+1.
    4. fillna(0): before the first signal we hold nothing (cash at 0%).
    """
    missing = target_weights.index.difference(dates)
    if len(missing) > 0:
        raise ValueError(f"Signal dates not in the price index: {list(missing[:5])}")

    daily = target_weights.reindex(dates).ffill()
    daily = daily.shift(1)  # <-- the one-day trading lag (no look-ahead)
    return daily.fillna(0.0)


def turnover(weights: pd.DataFrame) -> pd.Series:
    """Total absolute weight traded each day: sum over assets of |w_d - w_{d-1}|.

    Counts both sides of a trade: swapping one name out of an equal-weight
    top 3 is sell 1/3 + buy 1/3 = 0.667. Going from cash to fully invested
    is 1.0. Because weights are forward-filled without drift, turnover is
    non-zero only on days the holdings change (the first day new weights
    apply). Consequence of ignoring drift: a month where the same 3 names
    stay in the top 3 shows zero turnover, while a real portfolio would
    trade a little to restore equal weights. Costs are slightly understated.
    """
    return weights.diff().abs().sum(axis=1)


def run_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    cost_bps: float = DEFAULT_COST_BPS,
    benchmark: str = BENCHMARK_TICKER,
) -> pd.DataFrame:
    """Daily backtest of month-end target weights, plus buy-and-hold benchmark.

    gross_return = sum over assets of held weight x that asset's daily return.
    transaction_cost = turnover x cost_bps / 10,000. It is charged on the
        first day the new weights apply (the day after the signal), which
        keeps turnover, cost and the new holdings on the same row.
    net_return = gross_return - transaction_cost.
    equity = growth of $1: cumulative product of (1 + net_return).

    The benchmark is SPY bought on the same first day and held, with no
    costs (a one-off 10 bps entry cost would not change anything visible).

    Output starts on the first day the strategy holds positions, so both
    equity curves begin from the same date and the comparison is fair.
    """
    returns = daily_returns(prices)
    weights = held_weights(target_weights, prices.index)
    asset_returns = returns[weights.columns]

    # Safety check: a held position must have a real return. Otherwise the
    # sum below would silently treat the missing return as 0%.
    if (asset_returns.isna() & (weights != 0)).any().any():
        raise ValueError("Missing return for an asset with non-zero weight.")

    # NaN returns only occur where weight is 0 (e.g. XLC before 2018); sum()
    # skips them, so they contribute nothing.
    gross = (weights * asset_returns).sum(axis=1)
    to = turnover(weights)
    cost = to * cost_bps / 10_000
    net = gross - cost

    result = pd.DataFrame(
        {
            "gross_return": gross,
            "turnover": to,
            "transaction_cost": cost,
            "net_return": net,
            "benchmark_return": returns[benchmark],
        }
    )

    first_invested = weights.index[weights.sum(axis=1) > 0][0]
    result = result.loc[first_invested:]
    result["equity"] = (1 + result["net_return"]).cumprod()
    result["benchmark_equity"] = (1 + result["benchmark_return"]).cumprod()
    return result
