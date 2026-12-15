# Concept Drift-Aware Graph Neural Networks for Equity Selection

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
2015-01-02 to 2026-12-15); 99 eligible
tickers — BK is dropped as delisted. Note the membership list is *today's*
index composition applied back to 2015, which introduces survivorship bias
(Section 5).

**Features (12).** All computed from data up to and
including each decision date $t$: `mom_20`, `mom_60`, `mom_120`, `mom_240`, `vol_20`, `vol_60`, `vol_120`, `rev_5`, `dist_high_252`, `dist_low_252`, `dv_trend_60`, `skew_120`.

**Monthly walk-forward protocol** (first trading day of each month from
2025-01-01; labels are 21-trading-day forward returns). Leakage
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
6 months, retrain threshold at
50% of the running IC level).


## 3. RQ1 — With vs. Without Graph

Table 1 reports the scheduled arm (dynamic graph) for all five models: mean
rank IC (Spearman, score vs. realized forward-return rank), its t-statistic
across evaluation dates, and the mean and Sharpe of the top-minus-bottom
decile spread. Table 2 isolates the GCN graph ablation (dynamic vs. static
correlation edges).

**Table 1. Scheduled arm, dynamic graph: ranking and spread metrics per model.**

| model   |   ic_mean |   ic_t_stat |   ic_n |   spread_mean |   spread_sharpe |
|:--------|----------:|------------:|-------:|--------------:|----------------:|
| lasso   |   -0.0214 |       -0.4  |     21 |        0.0125 |            0.41 |
| ridge   |   -0.0263 |       -0.56 |     21 |       -0.0031 |           -0.09 |
| gb      |   -0.0277 |       -0.65 |     21 |       -0.0063 |           -0.26 |
| mlp     |   -0.0312 |       -1.1  |     21 |       -0.0061 |           -0.29 |
| gcn     |    0.0311 |        0.64 |     21 |        0.0217 |            1.16 |

**Table 2. GCN graph ablation (scheduled arm): dynamic vs. static edges.**

| graph_arm   |   ic_mean |   ic_t_stat |   ic_n |   spread_mean |   spread_sharpe |
|:------------|----------:|------------:|-------:|--------------:|----------------:|
| dynamic     |    0.0311 |        0.64 |     21 |        0.0217 |            1.16 |
| static      |    0.0042 |        0.08 |     21 |        0.0105 |            0.36 |

![IC over time](../results/ic_over_time.png)

![Cumulative decile-spread curves](../results/cumulative_curves.png)

## 4. RQ2 — Drift-Awareness Arms

Table 3 compares frozen vs. scheduled vs. detector arms (all dynamic-graph
models, all windows present in the run). Detector-arm retrain events in this
run: 2025-09-02, 2025-10-01, 2025-11-03, 2025-12-01, 2026-01-02, 2026-02-02, 2026-03-02, 2026-04-01, 2026-05-01, 2026-06-01, 2026-07-01, 2026-08-03, 2026-09-01, 2026-10-01, 2026-11-02.

**Table 3. Arm comparison: frozen vs. scheduled vs. detector (dynamic graph).**

| model   | arm       | window       |   ic_mean |   ic_t_stat |   ic_n |   spread_mean |   spread_sharpe |
|:--------|:----------|:-------------|----------:|------------:|-------:|--------------:|----------------:|
| lasso   | frozen    | full         |   -0.0618 |       -1.61 |     21 |       -0.0059 |           -0.26 |
| lasso   | scheduled | full         |   -0.0214 |       -0.4  |     21 |        0.0125 |            0.41 |
| lasso   | detector  | full         |   -0.0394 |       -0.84 |     21 |        0.008  |            0.25 |
| lasso   | detector  | post\_warmup |   -0.0342 |       -0.59 |     15 |        0.0056 |            0.15 |
| ridge   | frozen    | full         |   -0.0349 |       -0.87 |     21 |        0.0052 |            0.24 |
| ridge   | scheduled | full         |   -0.0263 |       -0.56 |     21 |       -0.0031 |           -0.09 |
| ridge   | detector  | full         |   -0.0311 |       -0.72 |     21 |       -0.0002 |           -0.01 |
| ridge   | detector  | post\_warmup |   -0.0433 |       -0.85 |     15 |       -0.0094 |           -0.24 |
| gb      | frozen    | full         |   -0.038  |       -0.89 |     21 |       -0.006  |           -0.32 |
| gb      | scheduled | full         |   -0.0277 |       -0.65 |     21 |       -0.0063 |           -0.26 |
| gb      | detector  | full         |   -0.0395 |       -0.84 |     21 |       -0.0114 |           -0.5  |
| gb      | detector  | post\_warmup |   -0.0667 |       -1.49 |     15 |       -0.0195 |           -0.79 |
| mlp     | frozen    | full         |   -0.0433 |       -1.2  |     21 |       -0.0058 |           -0.45 |
| mlp     | scheduled | full         |   -0.0312 |       -1.1  |     21 |       -0.0061 |           -0.29 |
| mlp     | detector  | full         |   -0.0681 |       -2.01 |     21 |       -0.0145 |           -0.68 |
| mlp     | detector  | post\_warmup |   -0.0292 |       -0.89 |     15 |       -0.0131 |           -0.56 |
| gcn     | frozen    | full         |   -0.0152 |       -0.32 |     21 |       -0.0048 |           -0.15 |
| gcn     | scheduled | full         |    0.0311 |        0.64 |     21 |        0.0217 |            1.16 |
| gcn     | detector  | full         |   -0.0136 |       -0.32 |     21 |        0.0146 |            0.74 |
| gcn     | detector  | post\_warmup |    0.0279 |        0.72 |     15 |        0.0215 |            1.35 |

![Arm comparison](../results/arm_comparison.png)

## 5. Limitations (Honest) and Next Steps

- **Small evaluation sample.** This run covers at most 21 monthly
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
  6 months; post-warmup windows are
  reported separately (when present) so the blind period is never mixed into
  the verdict.

**Next steps:** listwise ranking loss; GAT ablation; sector-graph edges
alongside correlation edges; regime-split evaluation.

## 6. Reproducibility Appendix

Everything in this report regenerates from two commands:

```bash
.venv/Scripts/python scripts/run_experiments.py            # full run
.venv/Scripts/python scripts/make_progress_report_2.py     # this report
```

Random seed: 0 (fixed everywhere). `results/run_config.json`:

*Note: this report ships as Markdown only; the Word/PDF toolchain used for
report 1 (`python-docx`) is not part of the sprint venv.*

```json
{
  "seed": 0,
  "horizon_days": 21,
  "arms": [
    "frozen",
    "scheduled",
    "detector"
  ],
  "graph_arms": [
    "static",
    "dynamic"
  ],
  "detector": {
    "warmup_months": 6,
    "threshold_frac": 0.5
  },
  "start": "2025-01-01",
  "quick": false,
  "data_start": "2015-01-02",
  "data_end": "2026-12-15",
  "n_tickers": 99,
  "n_decision_dates": 23
}
```
