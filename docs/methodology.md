# Methodology

## Hierarchy (M5 sample)
- Bottom: store-item series (80 sampled items x 10 stores = 800 series).
- Aggregations: store, state, total (summing matrix S).

## Base forecasts
- Seasonal-naive (7-day) for non-intermittent series.
- Croston SBA blended with seasonal-naive for intermittent series (zero share > 30% or ADI > 1.32).

## Reconciliation
- **Bottom-up:** aggregate bottom forecasts via S.
- **Top-down:** forecast total from history (seasonal-naive), disaggregate by historical mean proportions.
- **MinT-style (diagonal shrinkage):** reconcile using diagonal variance weights estimated from all-level residuals on a 28-day validation window.

## Evaluation
- Holdout: last 28 days.
- Metric: WAPE (mean/median across series per level). Mean WAPE at bottom level is inflated by sparse/intermittent series with small denominators; median is also reported.
