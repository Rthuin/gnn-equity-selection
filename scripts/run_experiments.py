"""One-command experiment runner.

Usage:
    python scripts/run_experiments.py [--quick] [--start YYYY-MM-DD]

Runs the full model x arm walk-forward grid over the merged package,
writes per-cell prediction CSVs, a metrics summary, report figures, and
a run-config JSON into ``results/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gnn_equity.backtest import (
    HORIZON,
    SEED,
    ICDriftDetector,
    build_dataset,
    decision_dates,
    run_walk_forward,
)
from gnn_equity.data import load_ohlcv
from gnn_equity.evaluation import (
    decile_spread,
    ic_summary,
    make_figures,
    rank_ic,
    spread_summary,
)

RESULTS_DIR = PROJECT_ROOT / "results"

MODELS = ["lasso", "ridge", "gb", "mlp", "gcn"]
ARMS = ["frozen", "scheduled", "detector"]
GRAPH_ARMS = ["static", "dynamic"]

DETECTOR_WARMUP = 6
DETECTOR_THRESHOLD_FRAC = 0.5


def _metrics_rows(pred: pd.DataFrame, window: str) -> dict:
    ic = ic_summary(rank_ic(pred))
    sp = spread_summary(decile_spread(pred))
    return {
        "window": window,
        "ic_mean": ic["mean"],
        "ic_t_stat": ic["t_stat"],
        "ic_n": ic["n"],
        "spread_mean": sp["mean"],
        "spread_sharpe": sp["sharpe"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true",
        help="use only the last 6 decision dates (smoke test)",
    )
    parser.add_argument(
        "--start", default="2025-01-01",
        help="first decision date (default 2025-01-01)",
    )
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading OHLCV data ...")
    raw = load_ohlcv(start="2015-01-01")
    close = raw["Close"]
    volume = raw["Volume"]

    # full-history decision dates: training draws from everything (purged
    # as usual); prediction EMISSION is restricted to the eval dates below
    all_dates = decision_dates(close, start="2015-01-01")
    eval_dates = decision_dates(close, start=args.start)
    if args.quick:
        eval_dates = eval_dates[-6:]
    print(
        f"Data range: {close.index[0].date()} .. {close.index[-1].date()}, "
        f"{len(close)} rows, {close.shape[1]} tickers; "
        f"{len(all_dates)} full-history decision dates "
        f"({all_dates[0].date()} .. {all_dates[-1].date()}); "
        f"{len(eval_dates)} eval dates"
        f" ({eval_dates[0].date()} .. {eval_dates[-1].date()})"
        if len(eval_dates)
        else "no eval dates"
    )
    if len(eval_dates) == 0:
        print("ERROR: no eval dates; aborting.")
        return 1

    print("Building cross-sections ...")
    dataset = build_dataset(close, volume, all_dates)

    preds: list[pd.DataFrame] = []
    by_arm: dict[str, list[pd.DataFrame]] = {}
    executed_cells: set[tuple[str, str, str]] = set()
    cell_times: dict[str, float] = {}

    def _run(model_name, arm, graph_arm="dynamic"):
        cell = (model_name, arm, graph_arm)
        if cell in executed_cells:
            raise AssertionError(f"Duplicate experiment cell requested: {cell}")
        executed_cells.add(cell)
        print(f"Running cell: model={model_name} arm={arm} graph_arm={graph_arm} ...")
        t0 = time.perf_counter()
        detector = (
            ICDriftDetector(
                warmup=DETECTOR_WARMUP,
                threshold_frac=DETECTOR_THRESHOLD_FRAC,
            )
            if arm == "detector"
            else None
        )
        pred = run_walk_forward(
            model_name, dataset, arm, graph_arm=graph_arm, detector=detector,
            eval_dates=eval_dates,
        )
        preds.append(pred)
        # one predictions CSV per arm (non-GCN) / per graph arm (GCN),
        # accumulating all models that ran that cell
        key = f"{arm}_{graph_arm}" if model_name == "gcn" else arm
        by_arm.setdefault(key, []).append(pred)
        elapsed = time.perf_counter() - t0
        print(f"  -> {len(pred)} rows (cell {key}) in {elapsed:.1f}s")
        cell_times[str(cell)] = elapsed
        return pred

    for model in MODELS:
        for arm in ARMS:
            _run(model, arm)

    # GCN graph-arm comparison (scheduled arm). The dynamic variant already
    # ran in the main loop (default graph_arm="dynamic"), so only static is
    # added here; each (model, arm, graph_arm) cell must appear exactly once.
    _run("gcn", "scheduled", graph_arm="static")

    assert len(executed_cells) == len(preds), "duplicate experiment cells executed"

    pred_all = pd.concat(preds, ignore_index=True)
    dup_mask = pred_all.duplicated(subset=["model", "arm", "graph_arm", "date", "ticker"])
    assert not dup_mask.any(), (
        f"duplicate prediction rows: {int(dup_mask.sum())} "
        f"(cells: {sorted(executed_cells)})"
    )

    for key, frames in by_arm.items():
        out = RESULTS_DIR / f"predictions_{key}.csv"
        pd.concat(frames, ignore_index=True).to_csv(out, index=False)
        print(f"Wrote {out}")

    print("Computing metrics summary ...")
    rows = []
    for (model, arm, graph_arm), g in pred_all.groupby(
        ["model", "arm", "graph_arm"], sort=False
    ):
        row = {"model": model, "arm": arm, "graph_arm": graph_arm}
        row.update(_metrics_rows(g, "full"))
        rows.append(row)
        if arm == "detector":
            eval_dates = sorted(pd.DatetimeIndex(g.date.unique()))
            if len(eval_dates) > DETECTOR_WARMUP:
                post = g[pd.to_datetime(g.date) > eval_dates[DETECTOR_WARMUP - 1]]
                prow = {"model": model, "arm": arm, "graph_arm": graph_arm}
                prow.update(_metrics_rows(post, "post_warmup"))
                rows.append(prow)
    metrics = pd.DataFrame(
        rows,
        columns=[
            "model", "arm", "graph_arm", "window",
            "ic_mean", "ic_t_stat", "ic_n", "spread_mean", "spread_sharpe",
        ],
    )
    metrics_path = RESULTS_DIR / "metrics_summary.csv"
    metrics.to_csv(metrics_path, index=False)
    print(f"  {len(metrics)} rows -> {metrics_path}")

    print("Rendering figures ...")
    figs = make_figures(pred_all, RESULTS_DIR)
    for f in figs:
        print(f"  -> {f}")

    config = {
        "seed": SEED,
        "horizon_days": HORIZON,
        "arms": ARMS,
        "graph_arms": GRAPH_ARMS,
        "detector": {
            "warmup_months": DETECTOR_WARMUP,
            "threshold_frac": DETECTOR_THRESHOLD_FRAC,
        },
        "start": args.start,
        "quick": args.quick,
        "data_start": str(close.index[0].date()),
        "data_end": str(close.index[-1].date()),
        # tradable universe: tickers actually appearing in predictions
        "n_tickers": int(pred_all["ticker"].nunique()),
        "n_tickers_raw": int(close.shape[1]),
        "n_decision_dates": int(len(all_dates)),
        "n_eval_dates": int(len(eval_dates)),
        "cell_runtime_seconds": {k: round(v, 1) for k, v in cell_times.items()},
    }
    config_path = RESULTS_DIR / "run_config.json"
    config_path.write_text(json.dumps(config, indent=2))
    print(f"Wrote {config_path}")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
