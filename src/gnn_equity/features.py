"""Leakage-safe feature and label construction.

Invariant: every computation slices the input frames with `.loc[:date]`
first and only then takes tails / computes statistics of that slice.
Future rows can never influence a result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import skew

from gnn_equity.data import eligible_tickers

FEATURE_COLUMNS = [
    "mom_20",
    "mom_60",
    "mom_120",
    "mom_240",
    "vol_20",
    "vol_60",
    "vol_120",
    "rev_5",
    "dist_high_252",
    "dist_low_252",
    "dv_trend_60",
    "skew_120",
]


def _slice_to_date(df: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """Rows up to and including `date` — the leakage firewall."""
    return df.loc[:date]


def _momentum(close_hist: pd.DataFrame, window: int) -> pd.Series:
    tail = close_hist.tail(window + 1)
    if len(tail) < window + 1:
        return pd.Series(np.nan, index=close_hist.columns)
    return tail.iloc[-1] / tail.iloc[0] - 1


def _volatility(close_hist: pd.DataFrame, window: int) -> pd.Series:
    tail = close_hist.tail(window + 1)
    if len(tail) < window + 1:
        return pd.Series(np.nan, index=close_hist.columns)
    rets = tail.pct_change().dropna(how="all")
    return rets.std(ddof=1) * np.sqrt(252)


def build_features(
    close: pd.DataFrame, volume: pd.DataFrame, date: pd.Timestamp
) -> pd.DataFrame:
    """Cross-sectional features at `date` for eligible tickers.

    Uses only rows <= `date` (sliced first, tails taken second).
    """
    close_hist = _slice_to_date(close, date)
    volume_hist = _slice_to_date(volume, date)
    tickers = eligible_tickers(close, date)
    tickers = [t for t in tickers if t in close_hist.columns]

    out = pd.DataFrame(index=pd.Index(tickers, name="ticker"), columns=FEATURE_COLUMNS)

    def _reindex(s: pd.Series) -> pd.Series:
        s = s.reindex(tickers)
        s.index = out.index
        return s

    for w in (20, 60, 120, 240):
        out[f"mom_{w}"] = _reindex(_momentum(close_hist, w))
    for w in (20, 60, 120):
        out[f"vol_{w}"] = _reindex(_volatility(close_hist, w))

    # rev_5: negated 5-day return
    tail6 = close_hist.tail(6)
    if len(tail6) < 6:
        rev5 = pd.Series(np.nan, index=close_hist.columns)
    else:
        rev5 = -(tail6.iloc[-1] / tail6.iloc[0] - 1)
    out["rev_5"] = _reindex(rev5)

    # dist_* relative to trailing 252-day max/min close
    tail252 = close_hist.tail(252)
    out["dist_high_252"] = _reindex(tail252.iloc[-1] / tail252.max() - 1)
    out["dist_low_252"] = _reindex(tail252.iloc[-1] / tail252.min() - 1)

    # dv_trend_60: mean dollar volume last 20d / last 60d
    dv = (close_hist * volume_hist).tail(60)
    if len(dv) < 60:
        dvt = pd.Series(np.nan, index=close_hist.columns)
    else:
        dvt = dv.tail(20).mean() / dv.mean()
    out["dv_trend_60"] = _reindex(dvt)

    # skew_120: scipy.stats.skew of last 120 daily returns
    tail121 = close_hist.tail(121)
    if len(tail121) < 121:
        sk = pd.Series(np.nan, index=close_hist.columns)
    else:
        rets = tail121.pct_change().dropna(how="all")
        sk = rets.apply(lambda c: skew(c.dropna()))
    out["skew_120"] = _reindex(sk)

    return out.astype(float)


def forward_return(
    close: pd.DataFrame, date: pd.Timestamp, horizon: int = 21
) -> pd.Series:
    """close[t + horizon] / close[t] - 1; NaN when t + horizon is beyond data."""
    close_hist = _slice_to_date(close, date)
    t0 = close_hist.iloc[-1]
    idx_pos = close.index.get_indexer([date])[0]
    end_pos = idx_pos + horizon
    if end_pos >= len(close.index):
        return pd.Series(np.nan, index=close.columns)
    future = close.iloc[end_pos]
    return future / t0 - 1


def rank_target(rets: pd.Series) -> pd.Series:
    """Cross-sectional percentile rank in [0, 1]."""
    return rets.rank(pct=True)


def standardize(
    train_feats: pd.DataFrame, apply_feats: pd.DataFrame
) -> pd.DataFrame:
    """Standardize `apply_feats` using mean/std from `train_feats` only."""
    mu = train_feats.mean()
    sd = train_feats.std(ddof=1)
    sd = sd.where(sd > 0, 1.0)
    return (apply_feats - mu) / sd
