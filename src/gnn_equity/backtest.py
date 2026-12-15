"""Purged monthly walk-forward backtest core (scheduled arm).

Leakage rules enforced here:
- Decision dates stop at the last date whose 21-day label matures in-sample.
- At decision date t, training cross-sections are exactly those whose label
  end (date position + 21) is <= t's position — labels never straddle t.
- Standardization stats are recomputed per decision date from the training
  rows only, so appending future data cannot move scores at past dates.
- The scheduled arm instantiates a FRESH model per decision date.
- GCN: one block-diagonal training graph (per-cross-section graphs, row
  offsets), and always the current cross-section's own graph at predict.
"""

from __future__ import annotations

from collections import namedtuple

import numpy as np
import pandas as pd
import torch

from gnn_equity.features import (
    build_features,
    forward_return,
    rank_target,
    standardize,
)
from gnn_equity.graph import correlation_edges
from gnn_equity.models import make_models

SEED = 0
HORIZON = 21

CrossSection = namedtuple(
    "CrossSection", "date X y tickers edge_index ret label_end"
)
CrossSection.__new__.__defaults__ = (None,)  # label_end optional


def decision_dates(close: pd.DataFrame, start: str = "2025-01-01") -> pd.DatetimeIndex:
    """First trading day of each month from `start` through the last date
    whose HORIZON-day forward label matures inside the frame."""
    idx = close.index
    limit = len(idx) - HORIZON - 1  # need pos + HORIZON <= len - 1
    if limit < 0:
        return pd.DatetimeIndex([])
    last = idx[limit]
    seen: set = set()
    firsts: list = []
    for ts in idx:
        p = ts.strftime("%Y-%m")
        if p not in seen:
            seen.add(p)
            firsts.append(ts)
    out = [t for t in firsts if pd.Timestamp(start) <= t <= last]
    return pd.DatetimeIndex(out)


def build_dataset(
    close: pd.DataFrame, volume: pd.DataFrame, dates
) -> list[CrossSection]:
    """Raw (unstandardized) cross-sections at each date.

    `label_end` is the trading day at position pos(date)+HORIZON, i.e. the
    last day covered by the cross-section's label; None when the label does
    not mature in-sample.
    """
    out: list[CrossSection] = []
    n = len(close.index)
    for t in dates:
        t = pd.Timestamp(t)
        X = build_features(close, volume, t)
        ret = forward_return(close, t, HORIZON).reindex(X.index)
        y = rank_target(ret)
        tickers = list(X.index)
        edge = correlation_edges(close, t, tickers)
        pos = int(close.index.get_indexer([t])[0])
        le = close.index[pos + HORIZON] if pos + HORIZON < n else None
        out.append(CrossSection(t, X, y, tickers, edge, ret, le))
    return out


def training_cross_sections(dataset: list[CrossSection], date) -> list[CrossSection]:
    """Purge rule: usable iff label_end <= decision date (label end <= t)."""
    t = pd.Timestamp(date)
    return [c for c in dataset if c.label_end is not None and c.label_end <= t]


def _block_diagonal(blocks: list[tuple[torch.Tensor | None, int]]) -> torch.Tensor:
    """Concatenate per-block (2,E) edge tensors with row offsets applied.

    Each block is an `(edge, n_rows)` pair; the offset advances by the
    block's actual surviving row count so rows of different dates stay
    correctly aligned even when some rows were dropped.
    """
    parts: list[torch.Tensor] = []
    offset = 0
    for e, n_rows in blocks:
        if e is None or e.numel() == 0:
            offset += n_rows
            continue
        parts.append(e + offset)
        offset += n_rows
    if not parts:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.cat(parts, dim=1).contiguous()


def _reindex_edges(edge: torch.Tensor | None, keep) -> torch.Tensor:
    """Re-map node ids through the surviving-ticker mask.

    `edge` was built for the full ticker list of a cross-section; rows whose
    ticker was dropped (NaN features / NaN target) disappear, so surviving
    tickers' node ids must shift to their new row positions and any edge
    touching a dropped ticker must be removed.
    """
    keep = np.asarray(keep, dtype=bool)
    if edge is None or edge.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    new_id = np.full(keep.shape[0], -1, dtype=np.int64)
    new_id[keep] = np.arange(int(keep.sum()))
    e = edge.numpy()
    src, dst = new_id[e[0]], new_id[e[1]]
    mask = (src >= 0) & (dst >= 0)
    out = np.stack([src[mask], dst[mask]])
    return torch.as_tensor(out, dtype=torch.long).contiguous()


def run_walk_forward(
    model_name: str,
    dataset: list[CrossSection],
    arm: str = "scheduled",
    graph_arm: str = "dynamic",
    detector=None,  # reserved: wired in a later task
) -> pd.DataFrame:
    """Long predictions frame: date, ticker, model, arm, graph_arm, score,
    rank_target, ret. Expanding window, purged, fresh model per date
    (scheduled arm)."""
    if arm != "scheduled":
        raise NotImplementedError(f"arm={arm!r} arrives in a later task")
    if not dataset:
        return pd.DataFrame(
            columns=["date", "ticker", "model", "arm", "graph_arm",
                     "score", "rank_target", "ret"]
        )

    static_edge = dataset[0].edge_index

    records: list[dict] = []
    for cs in dataset:
        train = training_cross_sections(dataset, cs.date)
        # the decision cross-section itself is never in training
        train = [c for c in train if c.date < cs.date]
        if not train:
            continue

        # per-block standardization with training-rows-only stats
        stats_frame = pd.concat([c.X for c in train])
        blocks = []
        for c in train:
            Xb = standardize(stats_frame, c.X)
            ok = Xb.notna().all(axis=1) & c.y.notna()
            base_edge = c.edge_index if graph_arm == "dynamic" else static_edge
            blocks.append(
                (Xb.loc[ok], c.y.loc[ok], _reindex_edges(base_edge, ok.to_numpy()))
            )
        X_fit = pd.concat([b[0] for b in blocks])
        y_fit = pd.concat([b[1] for b in blocks])
        if len(X_fit) == 0:
            continue  # no usable (fully non-NaN) training rows yet

        # GCN training graph: one block-diagonal edge_index; rows of
        # different dates stay disconnected. Block edges were re-mapped to
        # each block's surviving rows above, so offsets align with X_fit.
        if graph_arm not in ("dynamic", "static"):
            raise ValueError(f"unknown graph_arm={graph_arm!r}")
        edge_fit = _block_diagonal([(b[2], len(b[0])) for b in blocks])

        model = make_models(seed=SEED)[model_name]  # fresh per date
        model.fit(X_fit.to_numpy(), y_fit.to_numpy(), edge_index=edge_fit)

        X_ev = standardize(stats_frame, cs.X)
        ok_ev = X_ev.notna().all(axis=1) & cs.y.notna()
        X_ev = X_ev.loc[ok_ev]
        edge_ev = _reindex_edges(
            cs.edge_index if graph_arm == "dynamic" else static_edge,
            ok_ev.to_numpy(),
        )
        scores = model.predict(X_ev.to_numpy(), edge_index=edge_ev)

        for ticker, s in zip(X_ev.index, scores):
            records.append(
                {
                    "date": cs.date,
                    "ticker": ticker,
                    "model": model_name,
                    "arm": arm,
                    "graph_arm": graph_arm,
                    "score": float(s),
                    "rank_target": float(cs.y.loc[ticker]),
                    "ret": float(cs.ret.loc[ticker]),
                }
            )

    return pd.DataFrame(
        records,
        columns=["date", "ticker", "model", "arm", "graph_arm",
                 "score", "rank_target", "ret"],
    )
