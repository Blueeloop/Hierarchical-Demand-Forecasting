# Hierarchical Demand Forecasting (M5 Sample)

Compare bottom-up, top-down, and MinT-style reconciliation for retail demand forecasts across a store/state/total hierarchy.

## Business Question

Can reconciled forecasts improve accuracy across store, state, and national levels?

## Data

- **M5 Forecasting - Accuracy** (Walmart): daily unit sales (`sales_train_validation.csv`) and calendar.
- Source: https://www.kaggle.com/competitions/m5-forecasting-accuracy (mirror download via `src/download_data.py`).
- This run uses a reproducible sample: **80 items x 10 stores = 800 bottom series** (seed 20261204), 1,885 train days, 28-day holdout.

## Hierarchy

`bottom (store-item) -> store -> state -> total`

## Methods

- **Bottom-up:** forecast each bottom series, sum upward.
- **Top-down:** forecast total, disaggregate by historical mean proportions.
- **MinT-style (diagonal shrinkage):** reconcile base forecasts using residual-variance weights.

Base forecasts: seasonal-naive (7-day) with Croston-SBA blend for intermittent series.

## Results (mean WAPE)

| Level | Bottom-up | Top-down | MinT-shrink |
|---|---:|---:|---:|
| Total | 0.1003 | **0.0704** | 0.1245 |
| State | **0.1240** | 0.1636 | 0.1398 |
| Store | **0.1724** | 0.2088 | 0.2008 |
| Bottom (item-store) | **1.5817** (median 1.1537) | 1.8806 (1.1034) | 3.7130 (1.6256) |

![WAPE by level](figures/wape_by_level.png)

## Intermittency (key watch-out)

- Mean zero-share: 68.1% (median 72.9%); 95.9% series have ADI > 1.32.
- Bottom-level mean WAPE is inflated by sparse series with small denominators; median/aggregate WAPE is more informative.

## How to Run

```bash
py -3 -m pip install -r requirements.txt
py -3 src/download_data.py
py -3 src/hierarchical_forecast.py
```

## Limitations & Next Steps

- Sampled subset for runtime; full M5 is 30,490 series.
- Simple base forecasters; production would use LightGBM/ETS + covariates and full MinT (`hierarchicalforecast`/`statsforecast`).
- Evaluate WRMSSE (M5 metric) and add probabilistic intervals.
