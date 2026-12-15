"""Tests for gnn_equity.data: OHLCV loading/caching and universe eligibility."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gnn_equity.data import eligible_tickers, load_ohlcv


def _synthetic_close() -> pd.DataFrame:
    """500-day close frame for 3 tickers.

    - CLEAN: full 500 days, no NaN
    - GAPPER: full 500 days but one NaN inside the trailing 240 days
    - SHORTY: only 200 days of history (leading NaN before that)
    """
    idx = pd.bdate_range("2020-01-01", periods=500)
    rng = np.arange(500, dtype=float)
    frame = pd.DataFrame(
        {
            "CLEAN": 100.0 + rng,
            "GAPPER": 100.0 + rng,
            "SHORTY": np.where(rng >= 300, 100.0 + rng, np.nan),
        },
        index=idx,
    )
    frame.iloc[-100, frame.columns.get_loc("GAPPER")] = np.nan
    return frame


class TestEligibleTickers:
    def test_returns_only_clean_ticker(self):
        frame = _synthetic_close()
        date = frame.index[-1]
        assert eligible_tickers(frame, date) == ["CLEAN"]

    def test_min_rows_rule_excludes_short_history(self):
        frame = _synthetic_close()
        date = frame.index[-1]
        result = eligible_tickers(frame, date)
        assert "SHORTY" not in result  # only 200 rows (< min_rows=300)

    def test_trailing_gap_rule_excludes_gapper(self):
        frame = _synthetic_close()
        date = frame.index[-1]
        result = eligible_tickers(frame, date)
        assert "GAPPER" not in result  # NaN inside trailing 240 days

    def test_gap_before_trailing_window_is_eligible(self):
        frame = _synthetic_close()
        # Put the GAPPER NaN far outside the trailing 240-day window.
        frame.iloc[10, frame.columns.get_loc("GAPPER")] = np.nan
        frame.iloc[-100, frame.columns.get_loc("GAPPER")] = 100.0
        date = frame.index[-1]
        result = eligible_tickers(frame, date)
        assert result == ["CLEAN", "GAPPER"]

    def test_min_rows_parameter(self):
        # A ticker with 250 contiguous recent closes: fails the default
        # min_rows=300 but passes when the threshold is lowered.
        frame = _synthetic_close()
        frame["MID"] = np.where(
            np.arange(len(frame)) >= 250, 100.0, np.nan
        )
        date = frame.index[-1]
        assert "MID" not in eligible_tickers(frame, date)
        assert "MID" in eligible_tickers(frame, date, min_rows=200)


class TestLoadOhlcv:
    def test_cache_hit_skips_download(self, tmp_path, monkeypatch):
        cache = tmp_path / "sp100_ohlcv.csv"
        idx = pd.bdate_range("2020-01-01", periods=10)
        cols = pd.MultiIndex.from_tuples(
            [("Close", "AAPL"), ("Volume", "AAPL")]
        )
        frame = pd.DataFrame(
            np.arange(20, dtype=float).reshape(10, 2), index=idx, columns=cols
        )
        frame.to_csv(cache)

        import gnn_equity.data as data_mod

        def _boom(*args, **kwargs):
            raise AssertionError("download attempted despite cache hit")

        monkeypatch.setattr(data_mod, "_download_ohlcv", _boom)
        result = load_ohlcv(cache=cache)
        assert list(result.columns.get_level_values(0)) == ["Close", "Volume"]
        assert list(result["Close"].columns) == ["AAPL"]
        assert len(result) == 10

    def test_cache_miss_downloads_and_writes_cache(self, tmp_path, monkeypatch):
        cache = tmp_path / "sp100_ohlcv.csv"
        idx = pd.bdate_range("2020-01-01", periods=5)
        cols = pd.MultiIndex.from_tuples(
            [("Close", "AAPL"), ("Volume", "AAPL")]
        )
        fake = pd.DataFrame(
            np.arange(10, dtype=float).reshape(5, 2), index=idx, columns=cols
        )

        import gnn_equity.data as data_mod

        calls = []

        def _fake_download(start):
            calls.append(start)
            return fake

        monkeypatch.setattr(data_mod, "_download_ohlcv", _fake_download)
        result = load_ohlcv(cache=cache, start="2021-06-01")
        assert calls == ["2021-06-01"]
        assert cache.exists()
        assert result.shape == (5, 2)
        # A second call must hit the cache (no further downloads).
        result2 = load_ohlcv(cache=cache, start="2021-06-01")
        assert calls == ["2021-06-01"]
        pd.testing.assert_frame_equal(result, result2, check_freq=False)
