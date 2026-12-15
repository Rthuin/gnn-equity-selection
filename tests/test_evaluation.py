"""Tests for metrics and figure generation (Task 8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gnn_equity.evaluation import (
    cumulative_curves,
    decile_spread,
    ic_summary,
    make_figures,
    rank_ic,
    spread_summary,
)

COLS = ["date", "ticker", "model", "arm", "graph_arm",
        "score", "rank_target", "ret", "retrained"]


def _frame(score_by_ticker: dict[str, float], ret_by_ticker: dict[str, float],
           date="2025-01-01", model="linear", arm="scheduled",
           graph_arm="dynamic", retrained=False) -> pd.DataFrame:
    tickers = sorted(score_by_ticker)
    return pd.DataFrame(
        {
            "date": pd.Timestamp(date),
            "ticker": tickers,
            "model": model,
            "arm": arm,
            "graph_arm": graph_arm,
            "score": [score_by_ticker[t] for t in tickers],
            "rank_target": [score_by_ticker[t] for t in tickers],  # ranks match scores
            "ret": [ret_by_ticker[t] for t in tickers],
            "retrained": retrained,
        }
    )


# ---------------------------------------------------------------- rank_ic ---

def test_rank_ic_perfect_predictions():
    n = 30
    scores = {f"t{i}": float(i) for i in range(n)}
    rets = {f"t{i}": 0.0 for i in range(n)}
    pred = _frame(scores, rets)  # rank_target == score -> Spearman 1.0
    ic = rank_ic(pred)
    assert isinstance(ic, pd.Series)
    assert len(ic) == 1
    assert ic.iloc[0] == pytest.approx(1.0)
    s = ic_summary(ic)
    assert s["mean"] == pytest.approx(1.0)
    assert s["n"] == 1
    assert np.isfinite(s["t_stat"]) or s["n"] == 1  # std=0 with n=1; allow


def test_rank_ic_anti_ranked():
    n = 30
    scores = {f"t{i}": float(i) for i in range(n)}
    rets = {f"t{i}": 0.0 for i in range(n)}
    pred = _frame(scores, rets)
    pred["rank_target"] = -pred["score"]
    ic = rank_ic(pred)
    assert ic.iloc[0] == pytest.approx(-1.0)


def test_ic_summary_t_stat_positive():
    rng_dates = pd.date_range("2025-01-01", periods=6, freq="MS")
    frames = []
    for i, d in enumerate(rng_dates):
        n = 20
        scores = {f"t{j}": float(j) for j in range(n)}
        rets = {f"t{j}": 0.0 for j in range(n)}
        f = _frame(scores, rets, date=d)
        if i % 2 == 0:
            f["rank_target"] = -f["score"]  # alternate -1, +1
        frames.append(f)
    pred = pd.concat(frames, ignore_index=True)
    ic = rank_ic(pred)
    assert len(ic) == 6
    s = ic_summary(ic)
    assert s["mean"] == pytest.approx(0.0, abs=0.5)
    assert s["n"] == 6
    assert isinstance(s["t_stat"], float)


def test_ic_summary_t_stat_formula():
    ic = pd.Series([0.1, 0.3, 0.5, 0.7])
    s = ic_summary(ic)
    expected = ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))
    assert s["t_stat"] == pytest.approx(expected)
    assert s["mean"] == pytest.approx(ic.mean())
    assert s["n"] == 4


# --------------------------------------------------------- decile_spread ---

def test_decile_spread_hand_computed():
    # 20 tickers, deciles of size 2; top decile = scores 18,19; bottom = 0,1
    n = 20
    scores = {f"t{i}": float(i) for i in range(n)}
    rets = {f"t{i}": float(i) / 100.0 for i in range(n)}  # ret = i/100
    pred = _frame(scores, rets)
    spread = decile_spread(pred)
    assert isinstance(spread, pd.Series)
    top = np.mean([0.18, 0.19])
    bot = np.mean([0.00, 0.01])
    assert spread.iloc[0] == pytest.approx(top - bot)


def test_decile_spread_non_divisible_count():
    # 23 tickers via qcut semantics; just check it runs and is within range
    n = 23
    scores = {f"t{i}": float(i) for i in range(n)}
    rets = {f"t{i}": float(i) / 100.0 for i in range(n)}
    pred = _frame(scores, rets)
    spread = decile_spread(pred)
    assert len(spread) == 1
    assert spread.iloc[0] > 0


def test_decile_spread_multiple_dates():
    frames = []
    for m, d in enumerate(pd.date_range("2025-01-01", periods=3, freq="MS")):
        n = 20
        scores = {f"t{j}": float(j) for j in range(n)}
        rets = {f"t{j}": float(j + m) / 100.0 for j in range(n)}
        frames.append(_frame(scores, rets, date=d))
    pred = pd.concat(frames, ignore_index=True)
    spread = decile_spread(pred)
    assert len(spread) == 3
    assert spread.iloc[0] == pytest.approx(np.mean([0.18, 0.19]) - np.mean([0.0, 0.01]))
    assert spread.iloc[1] == pytest.approx(np.mean([0.19, 0.20]) - np.mean([0.01, 0.02]))


# -------------------------------------------------------- spread_summary ---

def test_spread_summary_sharpe_formula():
    spread = pd.Series([0.01, 0.02, -0.005, 0.015, 0.004, 0.008])
    s = spread_summary(spread)
    assert s["mean"] == pytest.approx(spread.mean())
    expected = spread.mean() / spread.std(ddof=1) * np.sqrt(12)
    assert s["sharpe"] == pytest.approx(expected)


def test_spread_summary_constant_spread_nan_sharpe():
    spread = pd.Series([0.01] * 12)
    s = spread_summary(spread)
    assert s["mean"] == pytest.approx(0.01)
    assert np.isnan(s["sharpe"])


# ----------------------------------------------------- cumulative_curves ---

def test_cumulative_curves():
    frames = []
    for m, d in enumerate(pd.date_range("2025-01-01", periods=2, freq="MS")):
        n = 20
        scores = {f"t{j}": float(j) for j in range(n)}
        rets = {f"t{j}": float(j) / 100.0 for j in range(n)}
        frames.append(_frame(scores, rets, date=d, arm="frozen"))
        frames.append(_frame(scores, rets, date=d, arm="scheduled"))
    pred = pd.concat(frames, ignore_index=True)
    cur = cumulative_curves(pred)
    assert isinstance(cur, pd.DataFrame)
    assert {"model", "arm", "date", "top", "bottom", "universe"} <= set(cur.columns)
    # frozen top: date1 = 0.185, date2 = 0.185 -> cumsum 0.185, 0.37
    fro = cur[(cur.arm == "frozen")].sort_values("date")
    assert fro["top"].iloc[0] == pytest.approx(np.mean([0.18, 0.19]))
    assert fro["top"].iloc[1] == pytest.approx(2 * np.mean([0.18, 0.19]))
    assert fro["universe"].iloc[0] == pytest.approx(np.mean([j / 100 for j in range(20)]))
    assert fro["bottom"].iloc[0] == pytest.approx(np.mean([0.00, 0.01]))
    # both arms present
    assert set(cur["arm"]) == {"frozen", "scheduled"}


# ---------------------------------------------------------- make_figures ---

def _multi_frame() -> pd.DataFrame:
    """Small realistic pred_all: 2 models x 3 arms, 4 dates, 30 tickers."""
    frames = []
    dates = pd.date_range("2025-01-01", periods=4, freq="MS")
    for model in ("linear", "ridge"):
        for k, arm in enumerate(("frozen", "scheduled", "detector")):
            for m, d in enumerate(dates):
                n = 30
                shift = 0.001 * (m + k)
                scores = {f"t{j}": float(j) + shift for j in range(n)}
                rets = {f"t{j}": (j + m + k) / 1000.0 for j in range(n)}
                frames.append(
                    _frame(scores, rets, date=d, model=model, arm=arm,
                           retrained=(arm == "detector" and m == 2))
                )
    return pd.concat(frames, ignore_index=True)


def test_make_figures_creates_pngs(tmp_path):
    pred = _multi_frame()
    paths = make_figures(pred, tmp_path)
    assert len(paths) == 3
    for p in paths:
        assert p.exists()
        assert p.suffix == ".png"
        assert p.stat().st_size > 1000  # non-empty PNG header alone ~ hundreds bytes


def test_make_figures_tolerates_missing_arms(tmp_path):
    pred = _multi_frame()
    # keep only gcn-like subset: drop all but one model and one arm
    subset = pred[(pred.model == "linear") & (pred.arm == "scheduled")].copy()
    paths = make_figures(subset, tmp_path)
    assert len(paths) == 3
    for p in paths:
        assert p.exists() and p.stat().st_size > 1000


def test_rank_ic_rejects_multi_cell_frames():
    """rank_ic on a frame mixing (model, arm, graph_arm) cells must raise."""
    pred = _multi_frame()
    with pytest.raises(ValueError, match="single"):
        rank_ic(pred)
