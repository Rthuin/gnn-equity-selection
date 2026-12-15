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
import torch

from gnn_equity import backtest
from gnn_equity.backtest import (
    ICDriftDetector,
    build_dataset,
    decision_dates,
    run_walk_forward,
)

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
            "score", "rank_target", "ret", "retrained",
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


def test_nan_rows_reindex_edges_to_surviving_tickers(frames, spy_env):
    """Dropping NaN rows must re-map edge_index node ids.

    One training cross-section and the eval cross-section get a ticker with
    all-NaN features; that ticker is dropped from the fit/predict rows. The
    GCN fit edge_index must contain only re-mapped edges of surviving
    tickers (exact-match check against the expected re-mapped block-diagonal
    graph), and predictions must align with the surviving eval rows.
    """
    close, volume = frames
    grid = decision_dates(close, start="2024-06-01")
    dataset = build_dataset(close, volume, grid)
    assert len(dataset) >= 3

    eval_cs = dataset[-1]
    train = [
        c for c in dataset if c.label_end is not None and c.label_end <= eval_cs.date
    ]
    train = [c for c in train if c.date < eval_cs.date]
    assert len(train) >= 2

    # poison one ticker's features in the FIRST training cross-section
    # and another ticker's features in the eval cross-section
    drop_train = train[0].X.index[0]
    drop_eval = eval_cs.X.index[1]
    train0 = train[0]._replace(X=train[0].X.copy())
    train0.X.loc[drop_train] = np.nan
    eval_mod = eval_cs._replace(X=eval_cs.X.copy())
    eval_mod.X.loc[drop_eval] = np.nan
    dataset = [eval_mod if c is eval_cs else (train0 if c is train[0] else c)
               for c in dataset]
    # train blocks as run_walk_forward sees them (i.e. with the poisoned X)
    train = [
        c for c in dataset
        if c.label_end is not None and c.label_end <= eval_mod.date and c.date < eval_mod.date
    ]

    out = run_walk_forward("spy", dataset, graph_arm="dynamic")

    # --- fit edge_index matches the expected re-mapped block diagonal ---
    fit = spy_env[-1]

    def remap(edge, keep):
        """Independent re-implementation: old node id -> new row position."""
        new_id = np.full(len(keep), -1, dtype=np.int64)
        new_id[np.asarray(keep, dtype=bool)] = np.arange(int(np.sum(keep)))
        e = np.asarray(edge)
        s, d = new_id[e[0]], new_id[e[1]]
        m = (s >= 0) & (d >= 0)
        return np.stack([s[m], d[m]])

    expected_parts = []
    offset = 0
    for c in train:
        Xb = backtest.standardize(pd.concat([d.X for d in train]), c.X)
        ok = Xb.notna().all(axis=1) & c.y.notna()
        n_keep = int(ok.sum())
        e = remap(c.edge_index, ok.to_numpy())
        if e.size > 0:
            expected_parts.append(torch.as_tensor(e) + offset)
        offset += n_keep
    expected = (
        torch.cat(expected_parts, dim=1).contiguous() if expected_parts
        else torch.empty((2, 0), dtype=torch.long)
    )
    got = fit["edge"]
    assert got is not None
    assert got.shape == expected.shape
    assert torch.equal(got.cpu(), expected)
    # the poisoned training ticker was actually dropped (test is meaningful)
    assert offset == len(train) * len(train[0].X) - 1

    # every node id points at a surviving row, and offsets use actual
    # surviving row counts (not edge maxima)
    n_fit = fit["X"].shape[0]
    assert got.numel() == 0 or int(got.max()) < n_fit

    # --- predictions align with surviving eval rows ---
    rows = out[out["date"] == eval_mod.date]
    assert drop_eval not in set(rows["ticker"])
    assert len(rows) == len(eval_mod.X) - 1
    # spy predict returns arange -> scores recover row positions
    assert list(rows["score"]) == list(range(len(rows)))


# --------------------------------------------------- drift arms (Task 7)

def test_detector_logic():
    """Pinned firing rule: mean(trailing[-warmup:]) <= threshold*baseline."""
    d = ICDriftDetector()
    assert d.should_retrain([0.1] * 6, baseline_ic=0.4) is True
    assert d.should_retrain([0.5] * 6, baseline_ic=0.4) is False
    # warmup: shorter histories never fire
    for hist in ([0.1] * 5, [], [-1.0] * 3):
        assert d.should_retrain(hist, baseline_ic=0.4) is False
    # custom params honored
    d2 = ICDriftDetector(warmup=3, threshold_frac=0.25)
    assert d2.should_retrain([0.05] * 3, baseline_ic=0.4) is True  # 0.05 <= 0.1
    assert d2.should_retrain([0.15] * 3, baseline_ic=0.4) is False  # 0.15 > 0.1
    # only the last `warmup` entries matter
    assert d.should_retrain([0.9] * 4 + [0.0] * 6, baseline_ic=0.4) is True


def test_frozen_fits_once(frames, spy_env):
    close, volume = frames
    grid = decision_dates(close, start="2024-01-01")
    dataset = build_dataset(close, volume, grid)
    out = run_walk_forward("spy", dataset, arm="frozen")
    n_dates = out["date"].nunique()
    assert n_dates >= 6
    assert len(spy_env) == 1  # exactly one fit, at the first decision date
    assert (out["arm"] == "frozen").all()
    assert not out["retrained"].any()


def _flip_dataset(n_months: int = 30, n: int = 10, seed: int = 3, flip_after: int = 12):
    """Synthetic cross-sections: y = +X[:,0] for the first `flip_after`
    months, y = -X[:,0] afterwards (ranks preserved under the sign flip)."""
    from gnn_equity.backtest import CrossSection

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_months, freq="MS")
    out = []
    for i, t in enumerate(dates):
        X = pd.DataFrame(
            rng.normal(size=(n, 3)),
            columns=["a", "b", "c"],
            index=[f"T{j:02d}" for j in range(n)],
        )
        sign = 1.0 if i < flip_after else -1.0
        y = sign * X["a"]
        label_end = t + pd.Timedelta(days=25)  # matures before next month's date
        out.append(
            CrossSection(
                date=t, X=X, y=y, tickers=list(X.index),
                edge_index=None, ret=y, label_end=label_end,
            )
        )
    return out, dates[flip_after]


def test_detector_end_to_end(monkeypatch):
    """After the y ~ X[:,0] relation flips, the detector arm refits (at least
    once, after the flip) while the frozen arm never refits."""
    ds, flip_date = _flip_dataset()

    # frozen with a counting spy: exactly one fit forever
    fits: list = []

    class CountingRidge:
        def __init__(self) -> None:
            self.n_fit = 0

        def fit(self, X, y, edge_index=None):
            self.n_fit += 1
            fits.append(self.n_fit)
            return self

        def predict(self, X, edge_index=None):
            return np.asarray(X)[:, 0]

    monkeypatch.setattr(backtest, "make_models", lambda seed=0: {"ridge": CountingRidge()})
    out_frozen = run_walk_forward("ridge", ds, arm="frozen")
    assert out_frozen["date"].nunique() >= 20
    assert len(fits) == 1

    # detector with the REAL ridge: retrained column must flag >= 1 post-flip
    out_det = run_walk_forward("ridge", ds, arm="detector")
    retrain_dates = sorted(out_det.loc[out_det["retrained"], "date"].unique())
    assert len(retrain_dates) >= 1
    assert all(pd.Timestamp(d) > flip_date for d in retrain_dates)
    assert (out_det["arm"] == "detector").all()
    assert not out_frozen["retrained"].any()


# ----------------------------------------------- final-review fixes ---

def test_eval_dates_train_on_full_history(frames, spy_env):
    """With eval_dates set, training draws from the FULL dataset while
    predictions are emitted only at the eval dates."""
    close, volume = frames
    full_grid = decision_dates(close, start="2022-06-01")
    eval_dates = decision_dates(close, start="2025-01-01")
    dataset = build_dataset(close, volume, full_grid)
    out = run_walk_forward("spy", dataset, eval_dates=eval_dates)
    # only eval dates emit predictions
    assert set(out["date"]) == set(eval_dates)

    # first fit trains on strictly more rows than a dataset restricted to
    # the eval period alone (i.e. pre-eval history enlarges training)
    n_full = spy_env[0]["X"].shape[0]
    ds_eval_only = build_dataset(close, volume, eval_dates)
    run_walk_forward("spy", ds_eval_only)
    n_eval_only = spy_env[-1]["X"].shape[0]
    assert n_full > n_eval_only


def test_full_history_gives_80plus_training_sections():
    """Spec pin: at the first 2025 eval date, the 2015-onwards monthly grid
    provides >= 80 matured training cross-sections."""
    from gnn_equity.data import load_ohlcv

    close = load_ohlcv()["Close"]
    full_grid = decision_dates(close, start="2015-01-01")
    eval_dates = decision_dates(close, start="2025-01-01")
    t0 = eval_dates[0]
    p0 = pos_of(close, t0)
    n_train = sum(1 for d in full_grid if pos_of(close, d) + HORIZON <= p0
                  and d < t0)
    assert n_train >= 80, (
        f"only {n_train} matured training cross-sections at {t0.date()}"
    )


def test_detector_consumes_only_matured_ic():
    """At decision date t, trailing IC may contain ONLY cross-sections whose
    label_end <= t (maturity evaluated at consumption time)."""
    from gnn_equity.backtest import CrossSection

    n_months, n = 24, 10
    rng = np.random.default_rng(5)
    dates = pd.date_range("2023-01-02", periods=n_months, freq="MS")
    ds = []
    for i, t in enumerate(dates):
        X = pd.DataFrame(
            rng.normal(size=(n, 3)), columns=["a", "b", "c"],
            index=[f"T{j:02d}" for j in range(n)],
        )
        y = X["a"]
        # label matures ~15 days AFTER the next decision date: the IC of
        # date t is NOT consumable at t+1 month, only at t+2 months
        ds.append(CrossSection(
            date=t, X=X, y=y, tickers=list(X.index), edge_index=None,
            ret=y, label_end=t + pd.Timedelta(days=45),
        ))

    seen: list[int] = []

    class RecordingDetector(backtest.ICDriftDetector):
        def should_retrain(self, trailing_ic, baseline_ic):
            seen.append(len(trailing_ic))
            return False

    out = run_walk_forward(
        "ridge", ds, arm="detector", detector=RecordingDetector()
    )
    assert out["date"].nunique() == n_months - 2  # first two lack training
    # the first call happens at the THIRD date (after the initial fit),
    # sees zero matured ICs (the 2nd date's label is still 15 days out),
    # and each later call sees exactly one more matured IC — never the
    # unmatured label of the immediately preceding date
    assert len(seen) == n_months - 3
    assert seen == list(range(n_months - 3))  # m-th call sees m ICs
    assert not out["retrained"].any()  # never fired; also pins fitted_once


def test_static_graph_edges_remapped_by_ticker(frames, monkeypatch):
    """Static arm must re-map the first date's edge tensor by TICKER NAME
    onto each cross-section (positional reuse would misalign when the
    ticker order differs); edges touching absent tickers are dropped."""
    close, volume = frames
    grid = decision_dates(close, start="2024-06-01")
    dataset = build_dataset(close, volume, grid)
    assert len(dataset) >= 3

    # reverse the ticker order of the LAST (eval) cross-section
    last = dataset[-1]
    rev = last._replace(
        X=last.X.iloc[::-1],
        y=last.y.reindex(last.X.iloc[::-1].index),
        tickers=list(last.X.iloc[::-1].index),
        ret=last.ret.reindex(last.X.iloc[::-1].index),
    )
    dataset = [rev if c is last else c for c in dataset]

    predict_edges: list = []

    class EdgeSpy:
        def fit(self, X, y, edge_index=None):
            return self

        def predict(self, X, edge_index=None):
            predict_edges.append(np.asarray(edge_index) if edge_index is not None
                                 else None)
            return np.arange(len(X), dtype=float)

    monkeypatch.setattr(backtest, "make_models",
                        lambda seed=0: {"spy": EdgeSpy()})
    run_walk_forward("spy", dataset, graph_arm="static")

    first_edge = dataset[0].edge_index.numpy()
    rev_index = rev.X.index
    got = predict_edges[-1]
    # same number of edges survive (all tickers present, just reordered)
    assert got.shape == first_edge.shape
    # every edge connects the SAME ticker pair as the static reference
    first_tickers = dataset[0].tickers
    for s, d, s0, d0 in zip(got[0], got[1], first_edge[0], first_edge[1]):
        assert rev_index[s] == first_tickers[s0]
        assert rev_index[d] == first_tickers[d0]
    # and it really was a permutation, so the test is meaningful
    assert list(rev_index) == list(reversed(first_tickers))
