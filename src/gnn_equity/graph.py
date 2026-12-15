"""Correlation-based kNN graph construction (leakage-safe).

Edges for a given date are built exclusively from close prices at or before
that date, restricted to the trailing ``window`` trading days.
"""

from __future__ import annotations

import pandas as pd
import torch


def edges_from_returns(returns: pd.DataFrame, k: int = 3) -> torch.Tensor:
    """Build a directed kNN edge_index from a returns DataFrame.

    For each asset, connect it to its ``k`` most-correlated peers
    (Pearson correlation of daily returns). Self-loops are excluded.

    Returns:
        torch.Tensor of shape ``(2, E)``, dtype long, on CPU.
    """
    corr = returns.corr()
    columns = list(corr.columns)
    edges: list[list[int]] = []
    for t in columns:
        peers = corr[t].drop(t).nlargest(k).index
        edges.extend([columns.index(t), columns.index(p)] for p in peers)
    if not edges:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def correlation_edges(
    close: pd.DataFrame,
    date: pd.Timestamp,
    tickers: list[str],
    window: int = 120,
    k: int = 3,
) -> torch.Tensor:
    """kNN edges from Pearson correlation over a trailing window ending at ``date``.

    Only rows with index <= ``date`` are used (inclusive), so appending
    future data cannot change the result. Columns are restricted to
    ``tickers`` (node order follows this list).
    """
    sub = close.loc[close.index <= date, tickers]
    returns = sub.pct_change().dropna(how="all").tail(window)
    return edges_from_returns(returns, k=k)
