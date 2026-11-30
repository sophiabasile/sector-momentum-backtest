"""Download and cache daily adjusted close prices for the sector ETFs and SPY."""

from pathlib import Path

import pandas as pd
import yfinance as yf

# The 11 SPDR sector ETFs. Note: XLRE starts Oct 2015 and XLC starts Jun 2018,
# so their columns are NaN before those dates.
SECTOR_TICKERS = [
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLY",
    "XLP", "XLU", "XLB", "XLRE", "XLC",
]
BENCHMARK_TICKER = "SPY"
ALL_TICKERS = SECTOR_TICKERS + [BENCHMARK_TICKER]

START_DATE = "2005-01-01"

# Resolve the cache path from this file's location so it works no matter
# where the code is run from (project root, notebooks/, tests/).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = PROJECT_ROOT / "data" / "prices.csv"


def download_prices(tickers: list[str], start: str) -> pd.DataFrame:
    """Download daily adjusted close prices from Yahoo Finance.

    We use *adjusted* close because it folds dividends and splits back into
    the price history. Daily percentage changes of adjusted close are
    therefore total returns, which is what an investor holding the ETF
    actually earns. Using raw close would understate returns, especially for
    high-dividend sectors like utilities (XLU) and staples (XLP).

    Returns a DataFrame indexed by date with one column per ticker.
    """
    raw = yf.download(
        tickers,
        start=start,
        auto_adjust=False,  # keep the explicit "Adj Close" column
        progress=False,
    )
    prices = raw["Adj Close"][tickers]  # reorder columns to match input
    prices.index.name = "Date"

    # yfinance doesn't raise on a failed ticker; it returns an all-NaN column.
    # Fail loudly so a bad download never gets written to the cache.
    missing = [t for t in tickers if prices[t].isna().all()]
    if missing:
        raise RuntimeError(f"Download failed for {missing}; cache not written.")
    return prices


def load_prices(
    tickers: list[str] = ALL_TICKERS,
    start: str = START_DATE,
    cache_path: Path = CACHE_PATH,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return adjusted close prices, using the CSV cache when it exists.

    Caching makes the backtest reproducible (everyone runs on the same
    snapshot of data) and avoids hitting Yahoo on every run. Pass
    refresh=True to force a fresh download and overwrite the cache.
    """
    if cache_path.exists() and not refresh:
        prices = pd.read_csv(cache_path, index_col="Date", parse_dates=True)
        return prices[tickers]

    prices = download_prices(tickers, start)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache_path)
    return prices


if __name__ == "__main__":
    df = load_prices()
    print(df.shape)
    print(df.head())
    print(df.apply(pd.Series.first_valid_index))
