import numpy as np
import pandas as pd
import torch

from gnn_equity.graph import correlation_edges, edges_from_returns


def _four_asset_returns(n=60, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 0.01, n)
    c = rng.normal(0, 0.01, n)
    noise = lambda: rng.normal(0, 0.001, n)
    return pd.DataFrame(
        {
            "A": a,
            "B": a + noise(),
            "C": c,
            "D": c + noise(),
            "dates": pd.bdate_range("2024-01-02", periods=n),
        }
    ).set_index("dates")


def test_known_edges():
    rets = _four_asset_returns()
    ei = edges_from_returns(rets, k=2)
    assert isinstance(ei, torch.Tensor)
    assert ei.dtype == torch.long
    assert ei.shape[0] == 2
    assert ei.device.type == "cpu"
    pairs = set(map(tuple, ei.t().tolist()))
    assert ("A", "B") not in pairs  # positional, use indices
    idx = {t: i for i, t in enumerate(rets.columns)}
    for u, v in [(idx["A"], idx["B"]), (idx["B"], idx["A"]),
                 (idx["C"], idx["D"]), (idx["D"], idx["C"])]:
        assert (u, v) in pairs
    assert all(u != v for u, v in pairs)  # no self-loops


def test_edges_invariant_to_future_data():
    rets = _four_asset_returns()
    close = (1 + rets).cumprod()
    date = rets.index[-5]
    base = correlation_edges(close, date, list(rets.columns), window=30, k=2)
    # append garbage future rows AFTER date
    future = pd.DataFrame(
        np.random.default_rng(7).normal(0, 0.5, (10, 4)),
        index=pd.bdate_range(rets.index[-1] + pd.Timedelta(days=1), periods=10),
        columns=rets.columns,
    )
    corrupted = pd.concat([close, future])
    after = correlation_edges(corrupted, date, list(rets.columns), window=30, k=2)
    assert torch.equal(base, after)


def test_edge_count_bounds():
    rng = np.random.default_rng(1)
    rets = pd.DataFrame(
        rng.normal(0, 0.02, (100, 10)),
        index=pd.bdate_range("2024-01-02", periods=100),
        columns=[f"T{i}" for i in range(10)],
    )
    ei = edges_from_returns(rets, k=3)
    assert 2 * 10 <= ei.shape[1] <= 2 * 10 * 3
