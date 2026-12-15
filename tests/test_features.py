import numpy as np
import pandas as pd
import pytest

from gnn_equity.features import (
    build_features,
    forward_return,
    rank_target,
    standardize,
)


def _make_frames(n_rows=400, n_cols=3, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n_rows)
    close = pd.DataFrame(
        100 * np.cumprod(1 + 0.001 * rng.standard_normal((n_rows, n_cols)), axis=0),
        index=idx,
        columns=list("ABC"),
    )
    volume = pd.DataFrame(
        rng.uniform(1e6, 2e6, (n_rows, n_cols)), index=idx, columns=list("ABC")
    )
    return close, volume


def test_forward_return_excludes_day_t():
    n = 300
    idx = pd.bdate_range("2018-01-01", periods=n)
    close = pd.DataFrame({"X": 1.01 ** np.arange(n)}, index=idx)
    date = idx[150]
    fr = forward_return(close, date, horizon=21)
    assert fr["X"] == pytest.approx(1.01**21 - 1)
    # near the end: t+21 beyond data -> NaN
    fr_end = forward_return(close, idx[n - 10], horizon=21)
    assert pd.isna(fr_end["X"])


def test_features_invariant_to_future_data():
    close, volume = _make_frames()
    date = close.index[-60]
    f1 = build_features(close, volume, date)

    garbage_idx = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=50)
    junk_close = pd.DataFrame(
        np.tile(close.iloc[[-1]].values * 10, (50, 1)).cumprod(axis=0),
        index=garbage_idx,
        columns=close.columns,
    )
    junk_volume = pd.DataFrame(
        np.tile(volume.iloc[[-1]].values * 10, (50, 1)),
        index=garbage_idx,
        columns=volume.columns,
    )
    close2 = pd.concat([close, junk_close])
    volume2 = pd.concat([volume, junk_volume])
    f2 = build_features(close2, volume2, date)

    pd.testing.assert_frame_equal(f1, f2)


def test_mom_and_vol_values():
    # deterministic closes; enough rows for eligibility (min_rows=300)
    n = 320
    idx = pd.bdate_range("2020-01-01", periods=n)
    base = np.linspace(100, 130, n)
    rets = np.diff(base) / base[:-1]
    close = pd.DataFrame({"X": base}, index=idx)
    volume = pd.DataFrame({"X": np.full(n, 1.0)}, index=idx)
    feats = build_features(close, volume, idx[-1])
    assert feats["mom_20"].iloc[0] == pytest.approx(base[-1] / base[-21] - 1)
    expected_vol = np.std(rets[-20:], ddof=1) * np.sqrt(252)
    assert feats["vol_20"].iloc[0] == pytest.approx(expected_vol)


def test_rank_target():
    s = pd.Series([0.1, -0.05, 0.2])
    r = rank_target(s)
    assert list(r) == pytest.approx([2 / 3, 1 / 3, 1.0])


def test_standardize_uses_train_stats():
    rng = np.random.default_rng(0)
    train = pd.DataFrame(rng.standard_normal((200, 2)), columns=["a", "b"]) * 5 + 1
    apply_ = pd.DataFrame(rng.standard_normal((100, 2)), columns=["a", "b"]) * 2 - 3
    out = standardize(train, apply_)
    expected = (apply_ - train.mean()) / train.std()
    pd.testing.assert_frame_equal(out, expected)
    # not equal to self-standardization of apply
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(out, (apply_ - apply_.mean()) / apply_.std())
