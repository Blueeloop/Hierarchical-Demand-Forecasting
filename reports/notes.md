# Notes

## Intermittency
The sampled M5 bottom series are highly intermittent (median zero-share ~72.9%, ~95.9% with ADI > 1.32). This makes bottom-level WAPE unstable when actuals are near zero; median WAPE and aggregate-level WAPE are more informative.

## Reconciliation tradeoff
- Top-down performed best at total level in this sample but loses item/store mix detail.
- Bottom-up preserves mix but amplifies noisy intermittent bottom forecasts.
- MinT-style shrinkage did not outperform bottom-up here, likely due to noisy residual variance estimates on sparse series and a simple diagonal approximation.

## Limitations
- Sampled subset (80 items) for runtime; full M5 has 30,490 series.
- Simple base forecasters; production would use LightGBM/ETS with covariates and proper MinT (e.g., `hierarchicalforecast`).
