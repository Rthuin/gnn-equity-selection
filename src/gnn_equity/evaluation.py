"""Metrics and figures for the walk-forward prediction frames.

Metric functions (`rank_ic`, `ic_summary`, `decile_spread`,
`spread_summary`, `cumulative_curves`) are pure pandas/scipy on the long
prediction frame produced by ``run_walk_forward`` (columns: date, ticker,
model, arm, graph_arm, score, rank_target, ret, retrained). Matplotlib is
used only inside :func:`make_figures` (Agg backend; no display needed).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "rank_ic",
    "ic_summary",
    "decile_spread",
    "spread_summary",
    "cumulative_curves",
    "make_figures",
]

# columns of the prediction frame
_ARM_KEY = ["model", "arm", "graph_arm"]


def _subset(pred: pd.DataFrame) -> pd.DataFrame:
    """Rows with finite score / rank_target / ret, indexed by group keys."""
    pred = pred.dropna(subset=["date", "score", "rank_target", "ret"])
    return pred


def rank_ic(pred: pd.DataFrame) -> pd.Series:
    """Spearman correlation of `score` vs `rank_target` per `date`.

    The frame must belong to a SINGLE (model, arm, graph_arm) cell — mixing
    cells would average heterogeneous IC series into one number per date,
    so a frame with more than one cell raises. Callers pre-group (see
    ``run_experiments`` / figure helpers for the grouping pattern).
    """
    pred = _subset(pred)
    keys = _ARM_KEY
    present = pred[keys].drop_duplicates()
    if len(present) > 1:
        raise ValueError(
            "rank_ic expects a single (model, arm, graph_arm) cell; got "
            f"{len(present)} cells: {present.to_dict('records')}. "
            "Group the prediction frame before calling rank_ic."
        )

    def _ic(g: pd.DataFrame) -> float:
        if len(g) < 2:
            return np.nan
        return g["score"].corr(g["rank_target"], method="spearman")

    ic = pred.groupby("date").apply(_ic)
    ic.name = "ic"
    return ic


def ic_summary(ic: pd.Series) -> dict:
    """mean, t_stat, n of a per-date IC series (t_stat = mean/(std/sqrt(n)))."""
    ic = pd.Series(ic).dropna()
    n = int(len(ic))
    if n == 0:
        return {"mean": float("nan"), "t_stat": float("nan"), "n": 0}
    mean = float(ic.mean())
    std = float(ic.std(ddof=1)) if n > 1 else float("nan")
    t_stat = mean / (std / np.sqrt(n)) if std and np.isfinite(std) else float("nan")
    return {"mean": mean, "t_stat": float(t_stat), "n": n}


def _deciles(df: pd.DataFrame, keys) -> pd.Series:
    """Decile labels (0..9) within each `keys` group, by `score`.

    Equivalent to ``pd.qcut(score.rank(method='first'), 10, labels=False)``
    per group: ranks are unique, so equal-width rank bins give equal-count
    deciles; label 9 = top decile, 0 = bottom.
    """
    rank = df.groupby(keys)["score"].rank(method="first")
    size = df.groupby(keys)["score"].transform("size")
    dec = np.floor((rank - 1.0) * 10.0 / size.clip(lower=1)).astype(int)
    dec = dec.clip(upper=9)
    small = size < 10
    if small.any():
        dec[small] = 4  # too few tickers: middle decile
    dec.name = "decile"
    return dec


def decile_spread(pred: pd.DataFrame) -> pd.Series:
    """Per date: mean `ret` of the top score decile minus the bottom decile."""
    pred = _subset(pred).copy()
    pred["decile"] = _deciles(pred, "date")
    top = pred[pred.decile == 9].groupby("date")["ret"].mean()
    bot = pred[pred.decile == 0].groupby("date")["ret"].mean()
    spread = (top - bot).dropna()
    spread.name = "spread"
    return spread


def spread_summary(spread: pd.Series) -> dict:
    """mean and annualized Sharpe (mean/std * sqrt(12)) of monthly spreads."""
    spread = pd.Series(spread).dropna()
    if len(spread) == 0:
        return {"mean": float("nan"), "sharpe": float("nan")}
    mean = float(spread.mean())
    std = float(spread.std(ddof=1)) if len(spread) > 1 else 0.0
    # constant (or numerically constant) spread -> Sharpe undefined
    sharpe = mean / std * np.sqrt(12) if std > 1e-12 * max(1.0, abs(mean)) else float("nan")
    return {"mean": mean, "sharpe": float(sharpe)}


def cumulative_curves(pred: pd.DataFrame) -> pd.DataFrame:
    """Cumulative sum of monthly top-decile / bottom-decile / universe-mean
    returns per model/arm/graph_arm."""
    pred = _subset(pred).copy()
    pred["decile"] = _deciles(pred, ["model", "arm", "graph_arm", "date"])
    g = pred.groupby(["model", "arm", "graph_arm", "date"])
    monthly = pd.DataFrame(
        {
            "top": g.apply(lambda x: x.loc[x.decile == 9, "ret"].mean()),
            "bottom": g.apply(lambda x: x.loc[x.decile == 0, "ret"].mean()),
            "universe": g["ret"].mean(),
        }
    ).reset_index()
    monthly = monthly.sort_values(["model", "arm", "graph_arm", "date"])
    monthly[["top", "bottom", "universe"]] = (
        monthly.groupby(["model", "arm", "graph_arm"])[["top", "bottom", "universe"]]
        .cumsum()
    )
    return monthly


def _default_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (10, 5),
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def _fig_ic(pred: pd.DataFrame, outdir: Path) -> Path:
    """IC over time per model (scheduled arm) with retrain events marked."""
    fig, ax = plt.subplots()
    sched = pred[(pred.arm == "scheduled") & (pred.graph_arm == "dynamic")]
    plotted = False
    for model, g in sched.groupby("model"):
        ic = rank_ic(g)
        ax.plot(ic.index, ic.to_numpy(), marker="o", label=model)
        plotted = True
        ev = g[g.retrained == True]  # noqa: E712
        if len(ev):
            for d in pd.DatetimeIndex(sorted(ev.date.unique())):
                if d in ic.index and np.isfinite(ic.loc[d]):
                    ax.axvline(d, color="grey", linestyle="--", alpha=0.6)
    if not plotted:  # e.g. no scheduled rows at all: fall back to all arms
        for (model, arm), g in pred.groupby(["model", "arm"]):
            ic = rank_ic(g)
            ax.plot(ic.index, ic.to_numpy(), marker="o", label=f"{model}/{arm}")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("Monthly rank IC over time (scheduled arm)")
    ax.set_ylabel("Spearman IC")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    out = outdir / "ic_over_time.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _fig_curves(pred: pd.DataFrame, outdir: Path) -> Path:
    fig, ax = plt.subplots()
    curves = cumulative_curves(pred)
    for (model, arm, graph_arm), g in curves.groupby(["model", "arm", "graph_arm"]):
        label = "/".join(str(x) for x in (model, arm, graph_arm))
        ax.plot(g.date, g.top, label=label)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("Cumulative top-decile return by model / arm")
    ax.set_ylabel("cumulative return (sum)")
    ax.legend(fontsize=7)
    fig.autofmt_xdate()
    out = outdir / "cumulative_curves.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _fig_arms(pred: pd.DataFrame, outdir: Path) -> Path:
    """Frozen vs scheduled vs detector comparison panel (top-decile cum)."""
    curves = cumulative_curves(pred)
    fig, ax = plt.subplots()
    colors = {"frozen": "tab:blue", "scheduled": "tab:orange", "detector": "tab:green"}
    for (model, arm, graph_arm), g in curves.groupby(["model", "arm", "graph_arm"]):
        if arm not in colors:
            continue
        ax.plot(
            g.date, g.top, color=colors[arm], alpha=0.8,
            label=arm if model == curves.model.iloc[0] else None,
        )
    # de-duplicated legend entries
    handles, labels = ax.get_legend_handles_labels()
    seen: set = set()
    keep = [(h, l) for h, l in zip(handles, labels)
            if not (l in seen or seen.add(l))]
    ax.legend([h for h, _ in keep], [l for _, l in keep], fontsize=9, title="arm")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("Frozen vs scheduled vs detector: cumulative top-decile return")
    ax.set_ylabel("cumulative return (sum)")
    fig.autofmt_xdate()
    out = outdir / "arm_comparison.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def make_figures(pred_all: pd.DataFrame, outdir: Path) -> list[Path]:
    """Write the three report figures as PNGs into `outdir`; returns paths.

    Tolerates missing arms/models in `pred_all` (each panel simply plots
    whatever groups exist).
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    _default_style()
    pred = _subset(pred_all)
    return [
        _fig_ic(pred, outdir),
        _fig_curves(pred, outdir),
        _fig_arms(pred, outdir),
    ]
