"""Build docs/progress_report_2.md from experiment artifacts in results/.

Every number in the generated tables comes from results/metrics_summary.csv
(rendered via DataFrame.to_markdown — no hand-typed metrics anywhere).
Detector retrain events are read from the prediction CSVs. The report prose
is qualitative; tables and figures are data-derived.

Run:  .venv/Scripts/python scripts/make_progress_report_2.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gnn_equity.data import load_ohlcv  # noqa: E402
from gnn_equity.features import FEATURE_COLUMNS  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "results"
OUT_PATH = PROJECT_ROOT / "docs" / "progress_report_2.md"

MODELS = ["lasso", "ridge", "gb", "mlp", "gcn"]

METRIC_COLS = [
    "ic_mean", "ic_t_stat", "ic_n", "spread_mean", "spread_sharpe",
]


def _fmt(df: pd.DataFrame) -> pd.DataFrame:
    """Round float metric columns for display (values still frame-derived)."""
    df = df.copy()
    for c in df.columns:
        if c in ("ic_mean", "spread_mean"):
            df[c] = df[c].map(lambda v: f"{v:+.4f}")
        elif c in ("ic_t_stat", "spread_sharpe"):
            df[c] = df[c].map(lambda v: f"{v:+.2f}")
        elif c == "ic_n":
            df[c] = df[c].map(lambda v: f"{int(v)}")
    return df


def rq1_tables(metrics: pd.DataFrame) -> tuple[str, str]:
    """Scheduled arm (dynamic graph, full window) all 5 models; GCN static vs dynamic."""
    sched = metrics[
        (metrics["arm"] == "scheduled")
        & (metrics["graph_arm"] == "dynamic")
        & (metrics["window"] == "full")
    ].set_index("model").reindex(MODELS).reset_index()
    assert sched["ic_n"].notna().all(), "missing scheduled-arm rows for a model"
    cols = ["model"] + METRIC_COLS
    t1 = _fmt(sched[cols]).to_markdown(index=False)

    gcn_cmp = metrics[
        (metrics["model"] == "gcn")
        & (metrics["arm"] == "scheduled")
        & (metrics["window"] == "full")
    ].set_index("graph_arm").reindex(["dynamic", "static"]).reset_index()
    assert gcn_cmp["ic_n"].notna().all(), "missing GCN graph-arm comparison rows"
    t2 = _fmt(gcn_cmp[["graph_arm"] + METRIC_COLS]).to_markdown(index=False)
    return t1, t2


def rq2_table(metrics: pd.DataFrame) -> str:
    """Frozen vs scheduled vs detector (dynamic graph), whatever windows exist."""
    sub = metrics[
        (metrics["graph_arm"] == "dynamic")
        & (metrics["arm"].isin(["frozen", "scheduled", "detector"]))
    ].copy()
    # render whatever windows are present (quick runs have only 'full')
    sub["model"] = pd.Categorical(sub["model"], categories=MODELS, ordered=True)
    sub["arm"] = pd.Categorical(
        sub["arm"], categories=["frozen", "scheduled", "detector"], ordered=True
    )
    sub = sub.sort_values(["model", "arm", "window"])
    sub["window"] = sub["window"].map(lambda w: w.replace("_", "\\_"))
    for c in ("model", "arm"):
        sub[c] = sub[c].astype(str)
    return _fmt(sub[["model", "arm", "window"] + METRIC_COLS]).to_markdown(index=False)


def detector_events() -> list[str]:
    """Dates on which the detector arm retrained, from the prediction CSV."""
    events: list[str] = []
    p = RESULTS_DIR / "predictions_detector.csv"
    if not p.exists():
        return events
    df = pd.read_csv(p)
    if "retrained" not in df.columns:
        return events
    trig = df[df["retrained"].astype(bool)].groupby("date").size()
    events = [str(d.date() if hasattr(d, "date") else d) for d in trig.index]
    return sorted(events)


def universe_description(config: dict) -> str:
    """Data-derived universe sentence: tradable count + exact delisted note."""
    raw = load_ohlcv()["Close"]
    n_raw = int(raw.shape[1])
    delisted = sorted(c for c in raw.columns if raw[c].isna().all())
    n_elig = config.get("n_tickers", n_raw - len(delisted))
    if delisted:
        dl = ", ".join(f"`{c}`" for c in delisted)
        dl_note = (
            f"of the {n_raw} downloaded columns, {dl} is an all-NaN column "
            "(no prices ever returned) and therefore never enters any "
            "cross-section"
            if len(delisted) == 1 else
            f"of the {n_raw} downloaded columns, {dl} are all-NaN columns "
            "(no prices ever returned) and therefore never enter any "
            "cross-section"
        )
    else:
        dl_note = f"all {n_raw} downloaded columns have usable price history"
    return (
        f"{n_elig} eligible tickers in the tradable universe "
        f"(the tickers actually appearing in the predictions); {dl_note}"
    )


def build_report() -> str:
    metrics = pd.read_csv(RESULTS_DIR / "metrics_summary.csv")
    config = json.loads((RESULTS_DIR / "run_config.json").read_text())
    t1, t2 = rq1_tables(metrics)
    t3 = rq2_table(metrics)
    events = detector_events()
    if events:
        events_str = ", ".join(events)
    else:
        events_str = (
            "none — the IC-drift detector never crossed its retraining "
            "threshold, so the detector arm degenerated to the frozen arm "
            "in this run"
        )
    n_periods = int(metrics["ic_n"].max())
    feats = ", ".join(f"`{f}`" for f in FEATURE_COLUMNS)
    config_block = json.dumps(config, indent=2)
    universe = universe_description(config)
    n_eval_dates = config.get("n_eval_dates", config.get("n_decision_dates"))

    # models whose scheduled-arm IC is undefined on some/all dates (e.g.
    # Lasso collapsing to intercept-only constant scores under full-history
    # training with its fixed alpha) are called out honestly
    sched_full = metrics[
        (metrics["arm"] == "scheduled")
        & (metrics["graph_arm"] == "dynamic")
        & (metrics["window"] == "full")
    ]
    n_dates = int(metrics["ic_n"].max())
    degenerate = sorted(
        m for m, n in zip(sched_full["model"], sched_full["ic_n"])
        if pd.notna(n) and int(n) < n_dates
    )
    if degenerate:
        names = ", ".join(degenerate)
        degenerate_note = (
            f" Note: {names} produced constant (intercept-only) scores on "
            "some evaluation dates under full-history training with the "
            "fixed hyperparameters, so its rank IC is undefined there "
            "(reported as NaN); the affected rows should be read as a "
            "degenerate model, not as missing data."
        )
    else:
        degenerate_note = ""

    # data-aware description of the detector's retrain pattern
    n_post_warmup = max(0, int(n_eval_dates) - int(config["detector"]["warmup_months"]))
    if n_eval_dates and events and n_post_warmup and len(events) >= n_post_warmup:
        detector_note = (
            f"the detector fired at every one of the {len(events)} "
            "post-warm-up decision dates, i.e. it degenerated to the "
            "scheduled arm under these conditions"
        )
    elif events:
        detector_note = (
            f"the detector fired on {len(events)} of {n_post_warmup} "
            "post-warm-up decision dates"
            if n_post_warmup
            else f"the detector fired on {len(events)} decision dates"
        )
    else:
        detector_note = (
            "the detector never fired, i.e. it degenerated to the frozen "
            "arm in this run"
        )

    quick_note = (
        "\n> **Note.** The numbers below come from a `--quick` smoke run over the "
        "last few decision dates only; the full-run regeneration replaces them "
        "(same generator, same schema).\n"
        if config.get("quick") else ""
    )

    return f"""# Concept Drift-Aware Graph Neural Networks for Equity Selection

**Second Progress Report — First Results**

ECE565 Data Mining · Batuhan Dogan · 15 December 2026

---

## 1. Recap and Methodology Deltas vs Report 1

Report 1 defined the two research questions this project is organized around:

- **RQ1 (with vs. without graph):** does a relation-graph GNN rank stocks better
  than non-graph baselines at identical features and identical evaluation?
- **RQ2 (drift awareness):** does adapting to concept drift — scheduled
  retraining, detector-triggered retraining, or a time-varying graph — preserve
  ranking quality under market non-stationarity?

The full pipeline (data, features, graph, models, purged walk-forward engine,
drift arms, metrics) is now implemented and has produced the first end-to-end
results. Relative to the methodology sketched in report 1, four deltas:

1. **Rank target for ALL models, not a listwise GNN loss.** Every model —
   Lasso, ridge, gradient boosting, MLP, GCN — trains on the cross-sectional
   percentile rank of the 21-day forward return (a pointwise surrogate for the
   ranking objective). A true listwise ranking loss (Feng et al., 2019) remains
   future work; the rank target already aligns all models with the
   cross-sectional ordering task and keeps the with/without-graph comparison
   fair, since every model uses the same target.
2. **LightGBM instead of XGBoost** for the gradient-boosting baseline — same
   model family, chosen for a lighter CPU-only dependency footprint.
3. **GCN only; GAT named as a future ablation.** The graph model in this report
   is a 2-layer GCN (Kipf & Welling, 2017). The attention variant (GAT) is
   deferred to the ablation phase.
4. **No regime-split evaluation yet.** The IC-over-time plot serves as the
   drift view for this report; formal calm-vs-high-volatility regime splits
   remain on the plan.

## 2. Experimental Setup

**Universe.** S&P 100 constituents downloaded via `yfinance` (daily OHLCV,
{config["data_start"]} to {config["data_end"]}); {universe}. Note the
membership list is *today's* index composition applied back to 2015, which
introduces survivorship bias (Section 5).

**Features ({len(FEATURE_COLUMNS)}).** All computed from data up to and
including each decision date $t$: {feats}.

**Model hyperparameters (fixed).** Lasso alpha = 0.01 and Ridge alpha = 1.0
(small fixed regularization strengths, chosen once on an internal
time-ordered validation split during development and kept fixed for
determinism — no per-date tuning anywhere); LightGBM with 300 trees,
learning rate 0.05, 15 leaves; MLP with hidden layers (32, 16) and sklearn
early stopping; GCN: 2 layers (in → 16 → 1), Adam lr = 1e-2, MSE on the
rank target, early stopping on a chronologically ordered 20% validation
slice.

**Monthly walk-forward protocol** (training cross-sections drawn from the
full history back to {config["data_start"]}; predictions emitted on the first
trading day of each month from {config["start"]}; labels are 21-trading-day
forward returns). Leakage
safeguards, enforced in code:

- **Purge rule:** at decision date $t$, a historical cross-section is usable
  for training only if its 21-day label has matured by $t$ (label end
  position ≤ position of $t$) — training labels never straddle the decision
  date.
- **Standardization:** features are standardized with mean/std computed from
  the training rows only, recomputed at every decision date, so future data
  can never move past scores.
- **Graph window:** correlation edges are computed from the trailing 120
  trading days ending at (and including) $t$ — never after it.
- **Label:** the 21-day forward return excludes day $t$ itself
  (close$[t+21]$/close$[t]$ − 1).

**Arms (RQ2).** *Frozen* trains once on the earliest window and never
updates. *Scheduled* retrains on a fresh model at every decision date.
*Detector* retrains only when an IC-drift detector alarms (warm-up
{config["detector"]["warmup_months"]} months, retrain threshold at
{int(config["detector"]["threshold_frac"] * 100)}% of the running IC level).

{quick_note}
## 3. RQ1 — With vs. Without Graph

Table 1 reports the scheduled arm (dynamic graph) for all five models: mean
rank IC (Spearman, score vs. realized forward-return rank), its t-statistic
across evaluation dates, and the mean and Sharpe of the top-minus-bottom
decile spread. Table 2 isolates the GCN graph ablation (dynamic vs. static
correlation edges).{degenerate_note}

**Table 1. Scheduled arm, dynamic graph: ranking and spread metrics per model.**

{t1}

**Table 2. GCN graph ablation (scheduled arm): dynamic vs. static edges.**

{t2}

![IC over time](../results/ic_over_time.png)

![Cumulative decile-spread curves](../results/cumulative_curves.png)

## 4. RQ2 — Drift-Awareness Arms

Table 3 compares frozen vs. scheduled vs. detector arms (all dynamic-graph
models, all windows present in the run). Detector-arm retrain events in this
run: {events_str}. Interpretation: with the current training-tail baseline,
{detector_note}; the honest reading is that this baseline (the freshly
fitted model's in-sample IC on the last 20% of training cross-sections) is
systematically generous relative to realized out-of-sample IC, so the
`mean(trailing) <= 0.5 x baseline` threshold is easy to cross. Replacing it
with a rolling baseline of *realized* ICs is the named fix (future work).

**Table 3. Arm comparison: frozen vs. scheduled vs. detector (dynamic graph).**

{t3}

![Arm comparison](../results/arm_comparison.png)

## 5. Limitations (Honest) and Next Steps

- **Small evaluation sample.** This run covers at most {n_periods} monthly
  evaluation periods; every table above reports the IC t-statistic alongside
  the mean, and nothing should be read as significant without it.
- **Survivorship bias.** The universe uses the *current* S&P 100 membership
  back to 2015; delisted constituents are absent, which flatters all models
  equally but inflates absolute levels.
- **Rank-target simplification.** All models share a pointwise rank target;
  this is a surrogate for — not equivalent to — the listwise ranking loss the
  literature prescribes for selection.
- **MLP early-stop asymmetry.** The MLP's early stopping uses a shuffled
  validation split inside the training span, while the GCN's validation slice
  is chronologically ordered; this asymmetry slightly favors the MLP and is a
  fairness caveat on the with/without-graph comparison.
- **Detector warm-up semantics.** The detector arm is blind for its first
  {config["detector"]["warmup_months"]} months; post-warmup windows are
  reported separately (when present) so the blind period is never mixed into
  the verdict.
- **Detector baseline is in-sample.** The retrain threshold compares realized
  trailing IC against the model's training-tail IC (in-sample by
  construction). Under these conditions the detector's firing pattern
  approaches that of a purely scheduled refit ({detector_note}); a rolling
  baseline of realized ICs is the named fix and remains future work.

**Next steps:** listwise ranking loss; GAT ablation; sector-graph edges
alongside correlation edges; regime-split evaluation.

## 6. Reproducibility Appendix

Everything in this report regenerates from two commands:

```bash
.venv/Scripts/python scripts/run_experiments.py            # full run
.venv/Scripts/python scripts/make_progress_report_2.py     # this report
```

Random seed: {config["seed"]} (fixed everywhere). `results/run_config.json`:

*Note: this report ships as Markdown only; the Word/PDF toolchain used for
report 1 (`python-docx`) is not part of the sprint venv.*

```json
{config_block}
```
"""


def main(argv=None) -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = build_report()
    OUT_PATH.write_text(report, encoding="utf-8")
    n_tables = report.count("**Table")
    n_figs = report.count("](../results/")
    print(f"Wrote {OUT_PATH} ({n_tables} tables, {n_figs} figures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
