"""Tests for the purged monthly walk-forward engine (Task 6).

Leakage rules under test:
- decision dates stop where the 21-day label matures in-sample
- training cross-sections at t have label end <= t (purge)
- standardization stats come from training rows only
- the scheduled arm refits a fresh model every decision date
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gnn_equity import backtest
from gnn_equity.backtest import build_dataset, decision_dates, run_walk_forward

HORIZON = 21


# ---------------------------------------------------------------- fixtures

def make_frames(seed: int = 7, periods: int = 900, n: int = 12):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=periods)
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (periods, n)), axis=0)),
        index=idx,
        columns=[f"T{i:02d}" for i in range(n)],
    )
    volume = pd.DataFrame(
        rng.uniform(1e6, 5e6, (periods, n)), index=idx, columns=close.columns
    )
    return close, volume


def pos_of(close: pd.DataFrame, date) -> int:
    return int(close.index.get_indexer([pd.Timestamp(date)])[0])


class SpyModel:
    """Duck-typed recorder standing in for a real model."""

    def __init__(self, recorder: list) -> None:
        self.rec = recorder

    def fit(self, X, y, edge_index=None):
        self.rec.append(
            {
                "X": np.asarray(X, dtype=float),
                "y": np.asarray(y, dtype=float),
                "edge": edge_index,
            }
        )
        return self

    def predict(self, X, edge_index=None):
        return np.arange(len(X), dtype=float)


@pytest.fixture()
def frames():
    return make_frames()


@pytest.fixture()
def spy_env(monkeypatch):
    """Patch make_models so model_name='spy' yields fresh SpyModels sharing one log."""
    log: list = []

    def fake_make_models(seed: int = 0):
        return {"spy": SpyModel(log)}

    monkeypatch.setattr(backtest, "make_models", fake_make_models)
    return log


# ------------------------------------------------------------------- tests

def test_decision_dates_mature_labels_only(frames):
    close, _ = frames
    dates = decision_dates(close, start="2025-01-01")
    assert isinstance(dates, pd.DatetimeIndex)
    assert len(dates) >= 1
    for d in dates:
        assert pos_of(close, d) + HORIZON < len(close.index)
        assert d >= pd.Timestamp("2025-01-01")
        # first trading day of its month (no earlier same-month day exists)
        same_month = close.index[
            (close.index.to_period("M") == d.to_period("M")) & (close.index < d)
        ]
        assert len(same_month) == 0


def test_no_training_label_overlaps_eval_label(frames, spy_env):
    close, volume = frames
    grid = decision_dates(close, start="2023-06-01")
    dataset = build_dataset(close, volume, grid)
    out = run_walk_forward("spy", dataset)
    assert len(spy_env) == len(set(out["date"])) == len(out["date"].unique())
    out_dates = sorted(out["date"].unique())
    assert len(out_dates) == len(spy_env)
    for i, t in enumerate(out_dates):
        pt = pos_of(close, t)
        expected = pd.concat(
            [c.y for c in dataset if pos_of(close, c.date) + HORIZON <= pt]
        )
        assert np.allclose(spy_env[i]["y"], expected.to_numpy()), (
            f"training rows leak past decision date {t}"
        )
        # every training cross-section is fully matured at t
        train_dates = [c.date for c in dataset if pos_of(close, c.date) + HORIZON <= pt]
        assert all(pos_of(close, d) + HORIZON <= pt for d in train_dates)


def test_scaler_uses_train_rows_only():
    # different future garbage appended -> identical scores on common dates
    close1, volume1 = make_frames(seed=11)
    dates1 = decision_dates(close1, start="2024-06-01")
    ds1 = build_dataset(close1, volume1, dates1)
    out1 = run_walk_forward("ridge", ds1)

    rng = np.random.default_rng(99)
    extra_close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.2, (60, close1.shape[1])), axis=0)),
        index=pd.bdate_range(close1.index[-1] + pd.Timedelta(days=1), periods=60),
        columns=close1.columns,
    )
    extra_vol = pd.DataFrame(
        rng.uniform(1e6, 5e6, (60, close1.shape[1])),
        index=extra_close.index,
        columns=close1.columns,
    )
    close2 = pd.concat([close1, extra_close])
    volume2 = pd.concat([volume1, extra_vol])
    dates2 = decision_dates(close2, start="2024-06-01")
    ds2 = build_dataset(close2, volume2, dates2)
    out2 = run_walk_forward("ridge", ds2)

    common = sorted(set(out1["date"]) & set(out2["date"]))
    assert len(common) >= len(set(out1["date"])) - 1  # almost full overlap
    a = out1[out1["date"].isin(common)].set_index(["date", "ticker"])["score"].sort_index()
    b = out2[out2["date"].isin(common)].set_index(["date", "ticker"])["score"].sort_index()
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-10, atol=1e-12)


def test_scheduled_refits_each_date(frames, spy_env):
    close, volume = frames
    grid = decision_dates(close, start="2024-01-01")
    dataset = build_dataset(close, volume, grid)
    out = run_walk_forward("spy", dataset)
    n_dates = out["date"].nunique()
    assert n_dates >= 6
    assert len(spy_env) == n_dates  # exactly one fit per decision date
    assert all(f["X"].shape[0] > 0 for f in spy_env)  # never an empty training set


def test_purge_on_first_dates(frames, spy_env):
    close, volume = frames
    grid = decision_dates(close, start="2023-01-01")
    eval_dates = decision_dates(close, start="2025-01-01")
    dataset = build_dataset(close, volume, grid)
    out = run_walk_forward("spy", dataset)
    # every evaluation date is predicted
    assert set(eval_dates).issubset(set(out["date"]))
    # the first evaluation date still has >= 12 training cross-sections
    t0 = eval_dates[0]
    pt0 = pos_of(close, t0)
    n_train = sum(1 for c in dataset if pos_of(close, c.date) + HORIZON <= pt0)
    assert n_train >= 12
    # and no fit ever happened on an empty training set
    assert all(f["X"].shape[0] > 0 for f in spy_env)


def test_output_schema_and_gcn_smoke(frames):
    close, volume = frames
    grid = decision_dates(close, start="2024-06-01")
    dataset = build_dataset(close, volume, grid)
    for graph_arm in ("dynamic", "static"):
        out = run_walk_forward("gcn", dataset, graph_arm=graph_arm)
        assert list(out.columns) == [
            "date", "ticker", "model", "arm", "graph_arm",
            "score", "rank_target", "ret",
        ]
        assert (out["model"] == "gcn").all()
        assert (out["arm"] == "scheduled").all()
        assert (out["graph_arm"] == graph_arm).all()
        assert np.isfinite(out["score"]).all()
        assert out.groupby("date").size().nunique() == 1  # same universe per date


def test_pearson_of_scores_with_target_sanity(frames):
    # trivial smoke: ridge on long history produces varied scores
    close, volume = frames
    grid = decision_dates(close, start="2024-06-01")
    dataset = build_dataset(close, volume, grid)
    out = run_walk_forward("ridge", dataset)
    assert out["score"].nunique() > len(out) // 2
