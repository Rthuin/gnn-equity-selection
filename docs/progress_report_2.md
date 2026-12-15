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
2015-01-02 to 2026-12-15); 98 eligible tickers in the tradable universe (the tickers actually appearing in the predictions); of the 99 downloaded columns, `BK` is an all-NaN column (no prices ever returned) and therefore never enters any cross-section. Note the
membership list is *today's* index composition applied back to 2015, which
introduces survivorship bias (Section 5).

**Features (12).** All computed from data up to and
including each decision date $t$: `mom_20`, `mom_60`, `mom_120`, `mom_240`, `vol_20`, `vol_60`, `vol_120`, `rev_5`, `dist_high_252`, `dist_low_252`, `dv_trend_60`, `skew_120`.

**Model hyperparameters (fixed).** Lasso alpha = 0.01 and Ridge alpha = 1.0
(small fixed regularization strengths, chosen once on an internal
time-ordered validation split during development and kept fixed for
determinism — no per-date tuning anywhere); LightGBM with 300 trees,
learning rate 0.05, 15 leaves; MLP with hidden layers (32, 16) and sklearn
early stopping; GCN: 2 layers (in → 16 → 1), Adam lr = 1e-2, MSE on the
rank target, early stopping on a chronologically ordered 20% validation
slice.

**Monthly walk-forward protocol** (training cross-sections drawn from the
full history back to 2015-01-02; predictions emitted on the first
trading day of each month from 2025-01-01; labels are 21-trading-day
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
6 months, retrain threshold at
50% of the running IC level).


## 3. RQ1 — With vs. Without Graph

Table 1 reports the scheduled arm (dynamic graph) for all five models: mean
rank IC (Spearman, score vs. realized forward-return rank), its t-statistic
across evaluation dates, and the mean and Sharpe of the top-minus-bottom
decile spread. Table 2 isolates the GCN graph ablation (dynamic vs. static
correlation edges). Note: lasso produced constant (intercept-only) scores on some evaluation dates under full-history training with the fixed hyperparameters, so its rank IC is undefined there (reported as NaN); the affected rows should be read as a degenerate model, not as missing data.

**Table 1. Scheduled arm, dynamic graph: ranking and spread metrics per model.**

| model   |   ic_mean |   ic_t_stat |   ic_n |   spread_mean |   spread_sharpe |
|:--------|----------:|------------:|-------:|--------------:|----------------:|
| lasso   |    0.0294 |        0.47 |     17 |        0.0183 |            0.61 |
| ridge   |   -0.0154 |       -0.33 |     23 |        0.0125 |            0.42 |
| gb      |   -0.0166 |       -0.51 |     23 |       -0.0122 |           -0.64 |
| mlp     |   -0.016  |       -0.49 |     23 |        0.0097 |            0.4  |
| gcn     |    0.0109 |        0.32 |     23 |        0.006  |            0.34 |

**Table 2. GCN graph ablation (scheduled arm): dynamic vs. static edges.**

| graph_arm   |   ic_mean |   ic_t_stat |   ic_n |   spread_mean |   spread_sharpe |
|:------------|----------:|------------:|-------:|--------------:|----------------:|
| dynamic     |    0.0109 |        0.32 |     23 |        0.006  |            0.34 |
| static      |    0.0026 |        0.08 |     23 |        0.0101 |            0.48 |

![IC over time](../results/ic_over_time.png)

![Cumulative decile-spread curves](../results/cumulative_curves.png)

## 4. RQ2 — Drift-Awareness Arms

Table 3 compares frozen vs. scheduled vs. detector arms (all dynamic-graph
models, all windows present in the run). Detector-arm retrain events in this
run: 2025-08-01, 2025-09-02, 2025-10-01, 2025-11-03, 2025-12-01, 2026-01-02, 2026-02-02, 2026-03-02, 2026-04-01, 2026-05-01, 2026-06-01, 2026-07-01, 2026-08-03, 2026-09-01, 2026-10-01, 2026-11-02. Interpretation: with the current training-tail baseline,
the detector fired on 16 of 17 post-warm-up decision dates; the honest reading is that this baseline (the freshly
fitted model's in-sample IC on the last 20% of training cross-sections) is
systematically generous relative to realized out-of-sample IC, so the
`mean(trailing) <= 0.5 x baseline` threshold is easy to cross. Replacing it
with a rolling baseline of *realized* ICs is the named fix (future work).

**Table 3. Arm comparison: frozen vs. scheduled vs. detector (dynamic graph).**

| model   | arm       | window       | ic_mean   | ic_t_stat   |   ic_n |   spread_mean |   spread_sharpe |
|:--------|:----------|:-------------|:----------|:------------|-------:|--------------:|----------------:|
| lasso   | frozen    | full         | +nan      | +nan        |      0 |       -0.0039 |           -0.26 |
| lasso   | scheduled | full         | +0.0294   | +0.47       |     17 |        0.0183 |            0.61 |
| lasso   | detector  | full         | +nan      | +nan        |      0 |       -0.0039 |           -0.26 |
| lasso   | detector  | post\_warmup | +nan      | +nan        |      0 |       -0.0004 |           -0.03 |
| ridge   | frozen    | full         | -0.0144   | -0.32       |     23 |        0.0138 |            0.5  |
| ridge   | scheduled | full         | -0.0154   | -0.33       |     23 |        0.0125 |            0.42 |
| ridge   | detector  | full         | -0.0164   | -0.37       |     23 |        0.0143 |            0.49 |
| ridge   | detector  | post\_warmup | -0.0330   | -0.61       |     17 |        0.013  |            0.39 |
| gb      | frozen    | full         | +0.0155   | +0.64       |     23 |        0.0174 |            0.77 |
| gb      | scheduled | full         | -0.0166   | -0.51       |     23 |       -0.0122 |           -0.64 |
| gb      | detector  | full         | -0.0154   | -0.45       |     23 |       -0.0106 |           -0.51 |
| gb      | detector  | post\_warmup | -0.0089   | -0.19       |     17 |       -0.0031 |           -0.13 |
| mlp     | frozen    | full         | -0.0134   | -0.41       |     23 |        0.0124 |            0.48 |
| mlp     | scheduled | full         | -0.0160   | -0.49       |     23 |        0.0097 |            0.4  |
| mlp     | detector  | full         | -0.0215   | -0.67       |     23 |        0.016  |            0.66 |
| mlp     | detector  | post\_warmup | +0.0147   | +0.40       |     17 |        0.0285 |            1.07 |
| gcn     | frozen    | full         | +0.0177   | +0.53       |     23 |       -0.0005 |           -0.02 |
| gcn     | scheduled | full         | +0.0109   | +0.32       |     23 |        0.006  |            0.34 |
| gcn     | detector  | full         | +0.0069   | +0.21       |     23 |       -0.0007 |           -0.04 |
| gcn     | detector  | post\_warmup | +0.0119   | +0.34       |     17 |        0.0003 |            0.02 |

![Arm comparison](../results/arm_comparison.png)

## 5. Limitations (Honest) and Next Steps

- **Small evaluation sample.** This run covers at most 23 monthly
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
- **Detector baseline is in-sample.** The retrain threshold compares realized
  trailing IC against the model's training-tail IC (in-sample by
  construction). Under these conditions the detector's firing pattern
  approaches that of a purely scheduled refit (the detector fired on 16 of 17 post-warm-up decision dates); a rolling
  baseline of realized ICs is the named fix and remains future work.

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
  "n_tickers": 98,
  "n_tickers_raw": 99,
  "n_decision_dates": 143,
  "n_eval_dates": 23,
  "cell_runtime_seconds": {
    "('lasso', 'frozen', 'dynamic')": 6.8,
    "('lasso', 'scheduled', 'dynamic')": 6.7,
    "('lasso', 'detector', 'dynamic')": 6.7,
    "('ridge', 'frozen', 'dynamic')": 7.0,
    "('ridge', 'scheduled', 'dynamic')": 6.8,
    "('ridge', 'detector', 'dynamic')": 6.8,
    "('gb', 'frozen', 'dynamic')": 7.1,
    "('gb', 'scheduled', 'dynamic')": 9.1,
    "('gb', 'detector', 'dynamic')": 8.8,
    "('mlp', 'frozen', 'dynamic')": 7.5,
    "('mlp', 'scheduled', 'dynamic')": 22.5,
    "('mlp', 'detector', 'dynamic')": 15.9,
    "('gcn', 'frozen', 'dynamic')": 8.6,
    "('gcn', 'scheduled', 'dynamic')": 33.8,
    "('gcn', 'detector', 'dynamic')": 16.9,
    "('gcn', 'scheduled', 'static')": 24.0
  }
}
```
