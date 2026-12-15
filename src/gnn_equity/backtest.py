"""Purged monthly walk-forward backtest core (scheduled arm).

Leakage rules enforced here:
- Decision dates stop at the last date whose 21-day label matures in-sample.
- At decision date t, training cross-sections are exactly those whose label
  end (date position + 21) is <= t's position — labels never straddle t.
- Standardization stats are recomputed per decision date from the training
  rows only, so appending future data cannot move scores at past dates.
- The scheduled arm instantiates a FRESH model per decision date; the
  frozen arm fits once; the detector arm refits only on IC-drift alarm.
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


def _remap_edges_by_ticker(
    edge: torch.Tensor | None, src_tickers: list[str], dst_tickers: list[str]
) -> torch.Tensor:
    """Re-map a static edge tensor onto a different cross-section's ticker list.

    The static arm reuses the first cross-section's graph everywhere; its
    node ids are positions in ``src_tickers``. Node ids in ``dst_tickers``
    are positional, so edges are re-mapped by TICKER NAME (never by
    position), and edges touching a ticker absent from ``dst_tickers``
    are dropped.
    """
    if edge is None or edge.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    pos = pd.Index(dst_tickers).get_indexer(pd.Index(src_tickers))
    e = edge.numpy()
    src, dst = pos[e[0]], pos[e[1]]
    mask = (src >= 0) & (dst >= 0)
    out = np.stack([src[mask], dst[mask]])
    return torch.as_tensor(out, dtype=torch.long).contiguous()


class ICDriftDetector:
    """Retrain trigger on realized information-coefficient decay.

    Fires iff the mean of the last ``warmup`` realized monthly Spearman ICs
    has fallen to ``threshold_frac`` of the IC the model achieved at fit
    time on (the tail of) its training data. Never fires before ``warmup``
    months of realized IC have accumulated.
    """

    def __init__(self, warmup: int = 6, threshold_frac: float = 0.5) -> None:
        self.warmup = warmup
        self.threshold_frac = threshold_frac

    def should_retrain(self, trailing_ic: list[float], baseline_ic: float) -> bool:
        if len(trailing_ic) < self.warmup:
            return False
        recent = float(np.mean(trailing_ic[-self.warmup :]))
        return bool(recent <= self.threshold_frac * baseline_ic)


def _spearman(a, b) -> float:
    """Spearman correlation of two equal-length sequences (NaN-safe)."""
    s1, s2 = pd.Series(np.asarray(a, dtype=float)), pd.Series(np.asarray(b, dtype=float))
    return float(s1.corr(s2, method="spearman"))


def run_walk_forward(
    model_name: str,
    dataset: list[CrossSection],
    arm: str = "scheduled",
    graph_arm: str = "dynamic",
    detector=None,
    eval_dates=None,
) -> pd.DataFrame:
    """Long predictions frame: date, ticker, model, arm, graph_arm, score,
    rank_target, ret, retrained. Expanding purged window.

    Arms:
    - ``scheduled``: fresh model fit at every decision date.
    - ``frozen``: one fit at the first usable decision date, reused after.
    - ``detector``: refit only when ``detector`` (default
      :class:`ICDriftDetector`) fires. ``baseline_ic`` is the Spearman IC
      of the freshly fitted model's predictions on the last 20% of training
      cross-sections (by time); ``trailing_ic`` is the realized per-month
      Spearman IC of the deployed model (scores vs realized rank_target).
      Maturity is evaluated at consumption time: at each decision date t,
      only the realized ICs of cross-sections whose label_end <= t enter
      the trailing window, so a label straddling t by even one trading day
      is never consumed.

    ``eval_dates`` (optional iterable of timestamps, e.g. a
    :class:`pd.DatetimeIndex`) restricts PREDICTION EMISSION to those
    dates; the training window keeps drawing from the FULL ``dataset``
    (purged as usual). Pass the dataset built over the whole history and
    ``eval_dates`` = the evaluation-period dates so early cross-sections
    enlarge training instead of emitting (pre-eval) predictions. With
    ``eval_dates=None`` every dataset date emits predictions (legacy
    behavior).

    Retrain events are exposed via the boolean ``retrained`` column: True on
    the rows of a decision date where a refit (beyond the initial fit)
    happened, so figures can mark those dates later. The initial fit is
    never flagged.
    """
    if arm not in ("scheduled", "frozen", "detector"):
        raise ValueError(f"unknown arm={arm!r}")
    if graph_arm not in ("dynamic", "static"):
        raise ValueError(f"unknown graph_arm={graph_arm!r}")
    if arm == "detector" and detector is None:
        detector = ICDriftDetector()

    if not dataset:
        return pd.DataFrame(
            columns=["date", "ticker", "model", "arm", "graph_arm",
                     "score", "rank_target", "ret", "retrained"]
        )

    if eval_dates is not None:
        emit = set(pd.DatetimeIndex(pd.to_datetime(list(eval_dates))))
        eval_set = [cs for cs in dataset if cs.date in emit]
    else:
        eval_set = list(dataset)

    # static arm: the graph of the FIRST dataset cross-section, re-mapped
    # by ticker name onto every other cross-section (positional reuse would
    # silently misalign node ids whenever the ticker list/order differs).
    static_edge = dataset[0].edge_index
    static_tickers = dataset[0].tickers

    def _base_edge(cs: CrossSection) -> torch.Tensor | None:
        if graph_arm == "dynamic":
            return cs.edge_index
        return _remap_edges_by_ticker(static_edge, static_tickers, cs.tickers)

    model = None
    fitted_once = False
    # detector state: realized ICs, appended only once matured
    trailing_ic: list[float] = []
    pending: list[tuple] = []  # (label_end, scores, y) awaiting maturity
    baseline_ic = float("nan")

    records: list[dict] = []
    for cs in eval_set:
        if arm == "detector":
            # maturity evaluated at consumption time: admit realized ICs of
            # cross-sections whose labels matured by this decision date
            matured = [p for p in pending if p[0] is not None and p[0] <= cs.date]
            pending = [p for p in pending if not (p[0] is not None and p[0] <= cs.date)]
            for _, s, y in matured:
                ic = _spearman(s, y)
                if np.isfinite(ic):
                    trailing_ic.append(ic)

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
            blocks.append(
                (Xb.loc[ok], c.y.loc[ok], _reindex_edges(_base_edge(c), ok.to_numpy()))
            )
        X_fit = pd.concat([b[0] for b in blocks])
        y_fit = pd.concat([b[1] for b in blocks])
        if len(X_fit) == 0:
            continue  # no usable (fully non-NaN) training rows yet

        # GCN training graph: one block-diagonal edge_index; rows of
        # different dates stay disconnected. Block edges were re-mapped to
        # each block's surviving rows above, so offsets align with X_fit.
        edge_fit = _block_diagonal([(b[2], len(b[0])) for b in blocks])

        # ---- arm-specific fit policy --------------------------------
        need_fit = False
        if arm == "scheduled" or model is None:
            need_fit = True
        elif arm == "detector" and detector.should_retrain(trailing_ic, baseline_ic):
            need_fit = True

        retrained = False
        if need_fit:
            model = make_models(seed=SEED)[model_name]
            model.fit(X_fit.to_numpy(), y_fit.to_numpy(), edge_index=edge_fit)
            if arm == "detector":
                # a fit beyond the very first one is a detector-triggered
                # retrain event
                retrained = fitted_once
                # baseline: IC of the fresh model on the last 20% of
                # training cross-sections (by time), with their own
                # block-diagonal subgraph.
                n_tail = max(1, int(np.ceil(0.2 * len(blocks))))
                tail = blocks[-n_tail:]
                X_tail = pd.concat([b[0] for b in tail])
                y_tail = pd.concat([b[1] for b in tail])
                edge_tail = _block_diagonal([(b[2], len(b[0])) for b in tail])
                pred = model.predict(X_tail.to_numpy(), edge_index=edge_tail)
                baseline_ic = _spearman(pred, y_tail.to_numpy())
            fitted_once = True

        X_ev = standardize(stats_frame, cs.X)
        ok_ev = X_ev.notna().all(axis=1) & cs.y.notna()
        X_ev = X_ev.loc[ok_ev]
        edge_ev = _reindex_edges(_base_edge(cs), ok_ev.to_numpy())
        scores = model.predict(X_ev.to_numpy(), edge_index=edge_ev)

        # realized IC of the deployed model on this month; stored and fed
        # to the detector's trailing window only once its label matures
        if arm == "detector":
            pending.append(
                (cs.label_end, scores, cs.y.loc[ok_ev].to_numpy())
            )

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
                    "retrained": retrained,
                }
            )

    return pd.DataFrame(
        records,
        columns=["date", "ticker", "model", "arm", "graph_arm",
                 "score", "rank_target", "ret", "retrained"],
    )
