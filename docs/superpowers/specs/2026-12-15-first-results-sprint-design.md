# First-Results Sprint — Design

**Date:** 2026-12-15 · **Deadline:** 2026-12-21 (Monday)
**Author:** Batuhan Dogan (with Claude) · **Deliverable:** Progress Report 2 with first experimental results

## Intent and Why

The professor asked for a report with **first results** by Monday 2026-12-21, followed by
a meeting. The user asked for the most advanced version feasible; scope can be walked
back after talking to the professor. The overriding quality bar: the user must not be
embarrassed in front of the professor — every number must be defensible, reproducible,
and free of data leakage.

The project's thesis is the controlled comparison (RQ1: GNN vs non-graph baselines;
RQ2: does drift-awareness preserve the advantage). First results must therefore cover
both RQs at least in a minimal-but-honest form.

## Goals

1. RQ1 experiment, run correctly: identical features, identical walk-forward evaluation
   for all models — Ridge/Lasso, gradient boosting, MLP, GCN.
2. RQ2 experiment, minimal matrix: frozen model vs scheduled retraining vs
   detector-triggered retraining; plus static vs time-varying graph for the GNN.
3. Report (`docs/progress_report_2.md` + PDF) with tables and figures, honest about
   limitations.
4. Everything reproducible: one command re-runs data → features → models → tables.

## Non-goals

- Sector-metadata graph (kept as stretch goal B; attempted only after A is complete).
- Fundamentals data (P/E etc.), transaction costs beyond a simple note, GAT variants,
  hyperparameter sweeps beyond a small validation grid.

## Anti-goals (would count as failure even if it "works")

- **Look-ahead leakage** of any kind — features, standardization, graph estimation, or
  model selection peeking at the future. This is the single fastest way to be
  discredited in the meeting.
- Cherry-picking eval periods or metrics after seeing results.
- Unverifiable claims in the report; every number must trace to a script output.

## Constraints

- CPU-only training (torch 2.9.1+cpu). ~98 stocks × daily data — trivially small; fine.
- Data source: Yahoo Finance via yfinance (PoC already used it). Close+volume from
  2024-01-01 to present (extends the cached CSV's 2025-01 start so 240-day features are
  available from early 2025 and the evaluation window covers ~22–24 monthly periods,
  2025-01 → 2026-12).
- Deadline 2026-12-21; buffer for report writing means experiments finish by 2026-12-19.
- Broken `.venv` (built under another user's Python 3.14) must be replaced.

## Approaches Considered

1. **A (chosen): full RQ1 + minimal RQ2 on price/volume features.** Complete story for
   both research questions; all features computable from OHLCV; risk contained because
   the pipeline skeleton already exists (PoC).
2. **B (stretch): A + sector-based graph comparison.** Adds novelty but yfinance
   sector metadata is flaky; only after A is done and written up.
3. **C: RQ1 only, polished.** Safe but shows the professor nothing about drift —
   contradicts the user's ask.

## Design

### Data

- Universe: same ~S&P 100 ticker list as the PoC; a ticker needs ≥ 300 days of history.
- Download daily OHLCV from 2024-01-01, cache to `data/sp100_ohlcv.csv` (fresh file;
  the close-only cache stays untouched for the PoC).
- Labels: next-month (21-trading-day) forward return, per stock, computed strictly
  after the decision date.

### Features (all computed from data ≤ t)

Momentum (20/60/120/240d), volatility (20/60/120d, annualized), 5-day reversal,
distance to 52-week high/low, dollar-volume 60d trend, and return skew (120d) —
roughly 12 features. Standardization: means/stds estimated on the trailing training
window only, applied cross-sectionally each decision date.

### Models (identical inputs, identical targets)

- Ridge and Lasso (small alpha grid, chosen on training-internal validation).
- Gradient boosting (LightGBM if it installs cleanly on CPU Windows; else sklearn
  HistGradientBoostingRegressor).
- MLP (2 hidden layers, early stopping on validation split).
- GCN (2 layers, same feature matrix; correlation kNN graph, k=3, 120d trailing
  window — estimated strictly from past returns).

Target: cross-sectional rank of next-month return (or raw forward return; final call
during implementation, stated in the report).

### Evaluation protocol (the part that must be bulletproof)

- Monthly decision dates, walk-forward: train on all data up to t (expanding window),
  predict ranks at t, evaluate over the next month, advance.
- Metrics: Spearman rank IC (mean, t-stat, monthly series), top-decile minus
  bottom-decile spread (mean, Sharpe), cumulative return curves of top decile vs
  universe, and a plot of IC over time (visual drift evidence).
- Purging: features at t use data ≤ t; labels use t+1..t+21; no overlap between the
  last training label and the evaluation label (gap of ≥ 21 days between train end and
  decision date, or train only on labels fully matured before t — implemented and
  stated explicitly).

### RQ2 (drift) design

Four arms, same models:

1. **Frozen:** train once on the first window, never retrain.
2. **Scheduled:** retrain every decision date (this is the RQ1 setup).
3. **Detector-triggered:** retrain only when a drift signal fires — trailing 6-month
   mean IC of the deployed model drops below a threshold (e.g., 0 or a fraction of its
  training IC), with the threshold fixed in advance and stated in the report.
4. **Graph dynamics (GNN only):** static graph (frozen at first window) vs the
   time-varying correlation graph of RQ1.

Deliverable from RQ2: a table (arm × model → IC, decile spread) plus the IC-over-time
figure with retraining events marked.

### Report

`docs/progress_report_2.md` → PDF, structure:
1. Recap of RQ1/RQ2 and methodology deltas since report 1
2. Experimental setup (universe, features, protocol — with leakage safeguards explicit)
3. RQ1 results (table + curves)
4. RQ2 results (arm table + annotated IC plot)
5. Honest limitations + next steps
Generated partly by a `scripts/make_progress_report_2.py` for reproducibility of tables.

### Code layout

- `scripts/run_experiments.py` — one entry point: data → features → all arms →
  `results/` (CSVs of predictions, metrics, figures).
- Small shared modules under `src/` (data, features, graph, models, evaluation) so the
  report script can import them without copy-paste.

## Decisions Made by the Builder (not by the user)

- Rebuild `.venv` (fresh, from this machine's Python 3.13); install torch-geometric,
  yfinance, lightgbm. Fallback to system Python if venv creation misbehaves.
- Data start 2024-01-01 (not 2025) to enable 240d features by 2025-01.
- Rank-target vs raw-return target: builder's call, documented in report.
- If LightGBM install fails on this machine, use sklearn HistGradientBoosting.

## Resolutions (from the builder check)

1. **Training-set construction / bootstrapping.** Sampling unit = **one cross-section
   per month** (all eligible stocks at that date, non-overlapping 21-day labels).
   To give the first decision date a real training set, data start moves from 2024 to
   **2015-01-01** — this also matches report 1's stated 2015–2025 data window, removing
   a methodology delta. Universe at each date: PoC ticker list ∩ ≥300 days history ∩
   non-missing (survivorship bias acknowledged in the report). Training size at the
   first 2025 decision date: ~80–110 monthly cross-sections ≈ 8–10k rows.
2. **Continuity with report 1.** Deltas are conscious and listed in the report's
   methodology-deltas section: (a) **target = cross-sectional rank (0–1) of next-month
   forward return for ALL models** — keeps report 1's ranking spirit while guaranteeing
   the identical-target fairness the comparison requires (listwise loss for GNNs
   specifically = future work); (b) LightGBM/HGB instead of XGBoost (same model
   family); (c) GCN only this sprint, GAT named as ablation for the final report;
   (d) no regime-split evaluation yet — the IC-over-time plot serves as the drift view.
3. **Purging variant.** Training samples are restricted to labels **fully matured by
   t** (label end ≤ t). The eval label spans t+1..t+21 by construction, so no overlap
   is possible; this is the variant stated in the report.
4. **Detector arm.** (a) Warm-up: report both the full window and the post-warm-up
   subset, clearly labelled; by construction the detector arm equals the frozen arm
   during warm-up. (b) Threshold baseline: training IC measured on a held-out tail
   (last 20% of training cross-sections, by time). (c) Coverage: arms 1–3 × all four
   models; arm 4 (graph dynamics) is GCN-only by definition.
5. **End-of-window.** Final eval date = last decision date whose 21-day label fully
   matures within the data; expect ~22 usable monthly periods.

## Risks

- **Small-sample noise:** ~24 monthly eval periods; report acknowledges this and never
  claims significance without a t-stat.
- **yfinance flakiness:** cache aggressively; retry; the 2025 CSV exists as fallback.
- **Negative results:** likely and acceptable — the controlled comparison *is* the
  thesis; report negative results plainly (per report 1's framing).
