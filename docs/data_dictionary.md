# Data Dictionary

## Source
- M5 Forecasting (Walmart) — `sales_train_validation.csv`, `calendar.csv` (downloaded via `src/download_data.py`).

## Key fields used
- `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`
- `d_1` ... `d_1913` daily unit sales

## Outputs
- `outputs/wape_by_level.csv` — mean/median WAPE and bias by method and hierarchy level
- `outputs/overall_metrics.csv` — overall mean/median WAPE
- `outputs/metrics_summary.json` — run metadata and summary
- `outputs/evaluation_summary.md` — human-readable summary
