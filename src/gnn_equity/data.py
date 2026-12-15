"""OHLCV loading, caching, and per-date universe eligibility.

Data layer of the leakage-safe backtesting package. Downloads S&P 100
constituents (approximate, PoC list) from Yahoo Finance, caches to CSV, and
provides point-in-time universe eligibility so later stages never see data
beyond the evaluation date.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_PATH = DATA_DIR / "sp100_ohlcv.csv"

FIELDS = ["Close", "Volume"]

# ~100 largest US caps (approximates the S&P 100; the eligibility check
# drops any ticker without enough history). Verbatim from the PoC script.
TICKERS = [
    "AAPL", "ABBV", "ABT", "ACN", "ADBE", "AMD", "AMGN", "AMT", "AMZN", "AVGO",
    "AXP", "BA", "BAC", "BK", "BKNG", "BLK", "BMY", "BRK-B", "C", "CAT",
    "CHTR", "CL", "CMCSA", "COF", "COP", "COST", "CRM", "CSCO", "CVS", "CVX",
    "DE", "DHR", "DIS", "DUK", "EMR", "F", "FDX", "GD", "GE", "GILD",
    "GM", "GOOG", "GOOGL", "GS", "HD", "HON", "IBM", "INTC", "INTU", "ISRG",
    "JNJ", "JPM", "KHC", "KO", "LIN", "LLY", "LMT", "LOW", "MA", "MCD",
    "MDLZ", "MDT", "META", "MMM", "MO", "MRK", "MS", "MSFT", "NEE", "NFLX",
    "NKE", "NVDA", "ORCL", "PEP", "PFE", "PG", "PLTR", "PM", "PYPL", "QCOM",
    "RTX", "SBUX", "SCHW", "SO", "SPG", "T", "TGT", "TMO", "TSLA", "TXN",
    "UNH", "UNP", "UPS", "USB", "V", "VZ", "WFC", "WMT", "XOM",
]


def _download_ohlcv(start: str) -> pd.DataFrame:
    """Download Close/Volume for TICKERS; return MultiIndex (field, ticker)."""
    import yfinance as yf

    raw = yf.download(TICKERS, start=start, auto_adjust=True, progress=False)
    return raw[FIELDS].copy()


def load_ohlcv(
    cache: Path = CACHE_PATH, start: str = "2015-01-01"
) -> pd.DataFrame:
    """Return the wide OHLCV frame, downloading and caching on a miss.

    Columns are a MultiIndex (field, ticker) with fields exactly Close and
    Volume; rows are trading days.
    """
    if cache.exists():
        return pd.read_csv(
            cache, index_col=0, parse_dates=True, header=[0, 1]
        )

    frame = _download_ohlcv(start)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache)
    return frame


def eligible_tickers(
    close: pd.DataFrame, date: pd.Timestamp, min_rows: int = 300
) -> list[str]:
    """Tickers tradable at `date`, using only data up to and including it.

    A ticker is eligible when it has at least `min_rows` non-NaN closes
    strictly up to and including `date`, and no missing close within the
    trailing 240 trading days ending at `date`.
    """
    hist = close.loc[close.index <= date]
    enough_rows = hist.columns[hist.notna().sum() >= min_rows]
    window = hist.tail(240)
    no_recent_gaps = [
        t for t in enough_rows if not window[t].isna().any()
    ]
    return no_recent_gaps
