# Sector Momentum Backtest

A backtest of cross-sectional momentum on the 11 SPDR sector ETFs, benchmarked
against SPY. Written in plain pandas, with no backtesting libraries, so every step can be
read and checked.

## Summary

Each month, the strategy holds the 3 sectors with the strongest 12-1 momentum, equal weight.
Over **Feb 2006 – Nov 2026**, net of 10 bps transaction costs, it **underperformed
SPY**: 9.37% vs 10.77% CAGR, and a Sharpe ratio of 0.56 vs 0.63, at the same
volatility (~19.2%). Its main advantage was a **smaller maximum drawdown**: −45.91%
vs −55.19% in 2008–09. It beat SPY in 49.2% of months and in 7 of 21 calendar
years. Results are similar across lookbacks, number of sectors held and
cost levels, but no tested setting beat SPY's Sharpe ratio over the full period.

## Results

Backtest period: 2006-02-01 to 2026-11-30 (5,240 trading days). Sharpe ratio uses a 0%
risk-free rate.

| | Strategy (net) | Strategy (gross) | SPY |
|---|---|---|---|
| CAGR | 9.37% | 9.94% | 10.77% |
| Annualized volatility | 19.23% | 19.23% | 19.26% |
| Sharpe ratio | 0.56 | 0.59 | 0.63 |
| Max drawdown | −45.91% | −45.73% | −55.19% |
| Drawdown peak → trough | 2008-05-20 → 2009-03-09 | 2008-05-20 → 2009-03-09 | 2007-10-09 → 2009-03-09 |
| Calmar ratio (CAGR / max drawdown) | 0.20 | 0.22 | 0.20 |
| Annual turnover | 5.18× | 5.18× | – |
| Share of months beating SPY | 49.2% | 50.4% | – |
| Growth of $1 | $6.44 | $7.18 | $8.39 |

Transaction costs reduced CAGR by 0.57 percentage points a year (9.94% gross → 9.37% net).

![Growth of $1, log scale](images/equity_curve.png)

![Drawdown from previous peak](images/drawdown.png)

## Strategy

- **Universe:** the 11 SPDR sector ETFs (XLK, XLF, XLE, XLV, XLI, XLY, XLP, XLU, XLB,
  XLRE, XLC).
- **Signal:** 12-1 momentum. At each month-end *t*, the signal is
  price[*t*−1] / price[*t*−12] − 1, the trailing 12-month return excluding the
  most recent month. The latest month is skipped because single-month returns tend to reverse.
- **Portfolio:** long the top 3 sectors, equal weight (1/3 each), rebalanced monthly.
- **Benchmark:** SPY, bought and held.

## Methodology

- **Data:** daily adjusted closing prices from Yahoo Finance (via `yfinance`), from Jan
  2005 onward, cached to `data/prices.csv`. Adjusted prices include dividends, so
  the returns are total returns.
- **No look-ahead:** weights are set from the signal at the month-end close *t* and first
  earn the return from close *t* to *t*+1. In code, this is a `shift(1)` on the daily
  weights. A unit test checks that the return on the signal day itself is not earned.
- **Late-launching ETFs:** XLRE (launched Oct 2015) and XLC (launched Jun 2018) are left out of the
  ranking until they have a full 12-month window. Missing prices are never filled in.
  The first year of data (2005) is used to build the first signal, so the backtest
  begins in Feb 2006.
- **Holdings between rebalances:** weights stay fixed at the target until the next rebalance.
- **Transaction costs:** turnover × 10 bps, where turnover = Σ|Δweight|. A trade
  that swaps one of the three sectors counts as 0.667 (sell 1/3, buy 1/3). SPY pays no
  costs.
- **Metrics:** based on 252 trading days a year. Sharpe ratio = mean / std × √252, using the
  average daily return (not CAGR). Max drawdown is measured from the running peak,
  including the starting $1.

## Robustness

Each table below changes one setting and keeps the defaults (12-1 lookback, top 3, 10
bps) for the rest. All variants are measured over the same dates. Strategy numbers are net of costs.
Code is in `src/robustness.py`; tables and charts are in section 6 of the notebook.

**In-sample vs out-of-sample.** The backtest runs once on the full history and the
daily results are then split at 2018-01-01. That way the first out-of-sample signals use 2017
prices instead of leaving the strategy in cash for a year while the signal builds up.

| Period | Series | CAGR | Volatility | Sharpe | Max drawdown | Turnover |
|---|---|---|---|---|---|---|
| Feb 2006 – Dec 2017 | Strategy | 6.32% | 19.11% | 0.42 | −45.91% | 5.46 |
| | SPY | 8.62% | 19.39% | 0.52 | −55.19% | – |
| Jan 2018 – Nov 2026 | Strategy | 13.60% | 19.39% | 0.76 | −30.20% | 4.80 |
| | SPY | 13.72% | 19.09% | 0.77 | −33.72% | – |

The strategy lagged SPY in both periods, by a lot in-sample and by very little
out-of-sample, with smaller drawdowns in both. The parameters come from
published research and were not tuned on 2006–2017, so this split mainly tests whether results hold across
market regimes rather than guarding against overfitting.

**Lookback** (all skip the most recent month):

| Lookback (months) | CAGR | Volatility | Sharpe | Max drawdown | Turnover |
|---|---|---|---|---|---|
| 3 | 7.34% | 18.82% | 0.47 | −47.62% | 11.73 |
| 6 | 8.22% | 18.73% | 0.52 | −45.32% | 7.63 |
| 9 | 9.21% | 19.51% | 0.55 | −48.29% | 6.22 |
| 12 | 9.37% | 19.23% | 0.56 | −45.91% | 5.18 |

**Number of sectors held:**

| Top N | CAGR | Volatility | Sharpe | Max drawdown | Turnover |
|---|---|---|---|---|---|
| 1 | 8.63% | 23.58% | 0.47 | −50.14% | 8.90 |
| 2 | 9.82% | 20.88% | 0.55 | −49.52% | 6.49 |
| 3 | 9.37% | 19.23% | 0.56 | −45.91% | 5.18 |
| 4 | 9.88% | 18.46% | 0.60 | −47.45% | 3.99 |
| 5 | 9.74% | 18.18% | 0.60 | −45.60% | 3.36 |

**Transaction costs** (bps per unit of turnover):

| Cost | CAGR | Volatility | Sharpe | Max drawdown | Turnover |
|---|---|---|---|---|---|
| 0 | 9.94% | 19.23% | 0.59 | −45.73% | 5.18 |
| 5 | 9.66% | 19.23% | 0.58 | −45.82% | 5.18 |
| 10 | 9.37% | 19.23% | 0.56 | −45.91% | 5.18 |
| 25 | 8.53% | 19.23% | 0.52 | −46.18% | 5.18 |
| 50 | 7.13% | 19.25% | 0.45 | −46.64% | 5.18 |

Longer lookbacks reduce turnover and improve the Sharpe ratio. Holding 4–5 sectors is
slightly better than holding 3. Even at 50 bps, the Sharpe ratio falls only from 0.59 to 0.45.
These tables cover the full period, including the out-of-sample years, so choosing new
defaults from them would contaminate the out-of-sample test.

**Rolling 3-year Sharpe ratio.** The strategy's trailing 3-year Sharpe ratio was above SPY's
on 30.2% of days (Feb 2009 – Nov 2026).

![Rolling 3-year Sharpe ratio](images/rolling_sharpe.png)

## Limitations

- **Fixed weights between rebalances.** Weights stay at exactly 1/3 all month. A real
  portfolio drifts as prices move, which this ignores. In effect it assumes free daily rebalancing, and
  it slightly understates turnover and costs.
- **Risk-free rate set to 0%.** Sharpe ratios are calculated on total returns rather than returns above
  T-bills. They are overstated in periods of positive interest rates (e.g. 2006–07,
  2023–26), for both the strategy and SPY.
- **Flat transaction cost model.** The same 10 bps per unit of turnover applies to every ETF,
  in every year and every market condition. Real costs vary with liquidity and volatility.
- **No slippage or market impact.** Trades are assumed to fill at the closing price.
- **Small universe.** With only 11 assets (9 before 2015) and 3 held at a time,
  results depend on a few sector calls and the ranking is noisy.
- **One data source.** Yahoo Finance adjusted prices are unaudited and can be revised
  between downloads.
- **No taxes, and only one out-of-sample split.**

## Project Structure

```
src/
  data.py          download and cache prices (Yahoo Finance)
  signals.py       month-end prices, momentum signal, top-N weights
  backtest.py      lagged daily weights, turnover, costs, returns
  metrics.py       CAGR, volatility, Sharpe, drawdown, Calmar, turnover, hit rate
  robustness.py    in/out-of-sample split, sensitivity tables, rolling Sharpe
tests/             unit tests: metrics, signal, look-ahead lag, robustness wiring
notebooks/
  analysis.ipynb   charts and tables (saves PNGs to images/)
images/            charts used in this README
data/              price cache (git-ignored, created on first run)
```

## How to Run

Tested with Python 3.13 on macOS.

```bash
git clone https://github.com/sophiabasile/sector-momentum-backtest.git
cd sector-momentum-backtest
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                           # uses synthetic data, so no download needed
jupyter notebook notebooks/analysis.ipynb
```

The price cache isn't committed, so the first run of the notebook downloads prices from Yahoo
Finance into `data/prices.csv`. A fresh download includes data up to the current date,
and Yahoo occasionally revises adjusted prices, so numbers can differ slightly
from the ones above (which use data through 2026-11-30). To force a fresh download, use
`load_prices(refresh=True)`.
