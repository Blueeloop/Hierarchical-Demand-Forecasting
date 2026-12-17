from __future__ import annotations

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'outputs'
FIG = ROOT / 'figures'
SEED = 20261204
H = 28
N_ITEMS = 80  # sampled items * 10 stores = 800 bottom series


def load_data():
    value_cols = [f'd_{i}' for i in range(1, 1914)]
    usecols = ['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id'] + value_cols
    sales = pd.read_csv(RAW / 'sales_train_validation.csv', usecols=usecols)
    cal = pd.read_csv(RAW / 'calendar.csv') # loaded for reference
    return sales, cal


def sample_items(sales: pd.DataFrame, n_items: int) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    items = sales['item_id'].unique()
    chosen = rng.choice(items, size=min(n_items, len(items)), replace=False)
    return sales[sales['item_id'].isin(chosen)].copy()


def build_bottom(df: pd.DataFrame):
    value_cols = [f'd_{i}' for i in range(1, 1914)]
    df = df.copy()
    df['series_id'] = df['store_id'] + '__' + df['item_id']
    df = df.set_index('series_id')
    meta = df[['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']].copy()
    Y = df[value_cols].astype(float)
    Y.columns = list(range(1, 1914))
    return Y, meta


def aggregate_hierarchy(Y: pd.DataFrame, meta: pd.DataFrame):
    bottom_ids = Y.index.tolist()
    n = len(bottom_ids)
    stores = sorted(meta['store_id'].unique().tolist())
    states = sorted(meta['state_id'].unique().tolist())
    S_rows = []
    level_ids = []
    level_names = []
    for st in stores:
        S_rows.append((meta['store_id'] == st).values.astype(float))
        level_ids.append(f'store[{st}]')
        level_names.append('store')
    for stt in states:
        S_rows.append((meta['state_id'] == stt).values.astype(float))
        level_ids.append(f'state[{stt}]')
        level_names.append('state')
    S_rows.append(np.ones(n, dtype=float))
    level_ids.append('total[ALL]')
    level_names.append('total')
    S = np.vstack(S_rows)
    return S, level_ids, level_names, bottom_ids


def wape(y_true, y_pred):
    denom = np.abs(y_true).sum()
    if denom == 0:
        return np.nan
    return np.abs(y_true - y_pred).sum() / denom


def seasonal_naive(train: np.ndarray, h: int, season: int = 7) -> np.ndarray:
    last = train[-season:] if len(train) >= season else train[-1:]
    reps = int(np.ceil(h / len(last)))
    return np.tile(last, reps)[:h]


def croston_sba(train: np.ndarray, h: int, alpha: float = 0.1) -> np.ndarray:
    demand = train[train > 0]
    if len(demand) == 0:
        return np.zeros(h)
    nz_idx = np.where(train > 0)[0]
    if len(nz_idx) < 2:
        rate = demand.mean() / max(len(train), 1)
        return np.full(h, rate)
    intervals = np.diff(nz_idx)
    z = demand[0]
    p = intervals[0] if len(intervals) > 0 else 1.0
    di = 1
    for t in range(nz_idx[0] + 1, len(train)):
        if train[t] > 0:
            z = alpha * train[t] + (1 - alpha) * z
            if di - 1 < len(intervals):
                p = alpha * intervals[max(di - 1, 0)] + (1 - alpha) * p
            di += 1
    p = max(p, 1e-6)
    forecast = (1 - alpha / 2) * (z / p)
    return np.full(h, max(forecast, 0.0))


def forecast_series(train: np.ndarray, h: int) -> np.ndarray:
    zero_share = (train == 0).mean()
    nz = np.where(train > 0)[0]
    adi = len(train) / max(len(nz), 1)
    if zero_share > 0.3 or adi > 1.32:
        f = croston_sba(train, h)
        sn = seasonal_naive(train, h)
        return 0.6 * f + 0.4 * sn
    return seasonal_naive(train, h)


def bottom_up(S, bottom_fc):
    return S @ bottom_fc


def top_down(S, bottom_fc, hist_bottom, hist_top_total):
    props = hist_bottom.mean(axis=1)
    total_prop = props.sum()
    props = np.ones_like(props) / len(props) if total_prop == 0 else props / total_prop
    top_fc = seasonal_naive(hist_top_total, bottom_fc.shape[1])
    td_bottom = np.outer(props, top_fc)
    return S @ td_bottom, td_bottom


def mint_reconcile(S, bottom_fc, resid_bottom):
    # MinT-style reconciliation with diagonal shrinkage variance from all-level residuals
    resid_all = S @ resid_bottom
    var = np.var(resid_all, axis=1)
    var = np.where(var < 1e-6, 1e-6, var)
    W_inv = np.diag(1.0 / var)
    StW = S.T @ W_inv  # 800 x n_levels
    M = StW @ S        # 800 x 800
    try:
        P = np.linalg.solve(M, StW)
    except np.linalg.LinAlgError:
        P = np.linalg.pinv(M) @ StW
    reconciled_bottom = P @ (S @ bottom_fc)
    reconciled_bottom = np.clip(reconciled_bottom, 0, None)
    return S @ reconciled_bottom, reconciled_bottom


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    sales, _cal = load_data()
    sales = sample_items(sales, N_ITEMS)
    Y, meta = build_bottom(sales)

    days = np.array(Y.columns)
    train_days = days[:-H]
    test_days = days[-H:]
    Y_train = Y[train_days].values
    Y_test = Y[test_days].values
    n_bottom, T = Y_train.shape

    S, level_ids, level_names, bottom_ids = aggregate_hierarchy(Y, meta)

    bottom_fc = np.zeros((n_bottom, H))
    resid_bottom = np.zeros((n_bottom, 28))
    val_start = T - 28
    for i in range(n_bottom):
        series = Y_train[i]
        bottom_fc[i] = forecast_series(series, H)
        val_true = series[val_start:]
        val_fc = forecast_series(series[:val_start], len(val_true))
        resid_bottom[i] = val_true - val_fc
        if (i + 1) % 200 == 0:
            print(f'forecasted {i + 1}/{n_bottom}')

    actual_all = S @ Y_test
    hist_total = (S @ Y_train)[-1]
    hist_bottom = Y_train

    bu_all = bottom_up(S, bottom_fc)
    td_all, td_bottom = top_down(S, bottom_fc, hist_bottom, hist_total)
    mint_all, mint_bottom = mint_reconcile(S, bottom_fc, resid_bottom)

    methods = {
        'bottom_up': (bu_all, bottom_fc),
        'top_down': (td_all, td_bottom),
        'mint_shrink': (mint_all, mint_bottom),
    }

    rows = []
    for mname, (pred_all, pred_bottom) in methods.items():
        for idx, (lid, lname) in enumerate(zip(level_ids, level_names)):
            yt = actual_all[idx]
            yp = pred_all[idx]
            rows.append({'method': mname, 'level': lname, 'series': lid, 'wape': wape(yt, yp), 'bias': float((yp.sum() - yt.sum()) / max(yt.sum(), 1e-6))})
        for i in range(n_bottom):
            yt = Y_test[i]
            yp = pred_bottom[i]
            rows.append({'method': mname, 'level': 'bottom_item_store', 'series': bottom_ids[i], 'wape': wape(yt, yp), 'bias': float((yp.sum() - yt.sum()) / max(yt.sum(), 1e-6))})

    res = pd.DataFrame(rows)
    summary = (res.groupby(['method', 'level'], as_index=False)
                 .agg(mean_wape=('wape', 'mean'), median_wape=('wape', 'median'), mean_bias=('bias', 'mean'), n_series=('series', 'nunique')))
    order = {'total': 0, 'state': 1, 'store': 2, 'bottom_item_store': 3}
    summary['level_order'] = summary['level'].map(order).fillna(9)
    summary = summary.sort_values(['level_order', 'method']).drop(columns='level_order')
    summary.to_csv(OUT / 'wape_by_level.csv', index=False)

    overall = res.groupby(['method'], as_index=False).agg(mean_wape=('wape', 'mean'), median_wape=('wape', 'median'))
    overall.to_csv(OUT / 'overall_metrics.csv', index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    pivot = summary.pivot(index='level', columns='method', values='mean_wape')
    pivot = pivot.reindex(['total', 'state', 'store', 'bottom_item_store'])
    pivot.plot(kind='bar', ax=ax)
    ax.set_ylabel('Mean WAPE')
    ax.set_title('Forecast WAPE by hierarchy level (M5 sample)')
    ax.set_xlabel('Level')
    ax.tick_params(axis='x', rotation=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / 'wape_by_level.png', dpi=160)
    plt.close(fig)

    zero_share = (Y_train == 0).mean(axis=1)
    adi = Y_train.shape[1] / np.maximum((Y_train > 0).sum(axis=1), 1)
    intermittency = {
        'n_bottom_series': int(n_bottom),
        'n_items_sampled': int(meta['item_id'].nunique()),
        'zero_share_mean': float(zero_share.mean()),
        'zero_share_median': float(np.median(zero_share)),
        'pct_series_intermittent_adi_gt_1_32': float((adi > 1.32).mean()),
        'pct_series_over_30pct_zero': float((zero_share > 0.3).mean()),
    }

    metrics = {
        'dataset': 'M5 (sales_train_validation, sampled items)',
        'sample': f'{int(meta["item_id"].nunique())} items x 10 stores = {n_bottom} bottom series',
        'train_days': int(T),
        'horizon_days': H,
        'hierarchy': ['total', 'state', 'store', 'bottom_item_store'],
        'methods': ['bottom_up', 'top_down', 'mint_shrink'],
        'intermittency': intermittency,
        'summary': summary.to_dict(orient='records'),
    }
    (OUT / 'metrics_summary.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')

    lines = [
        '# Hierarchical demand forecasting (M5 sample)',
        '',
        f"Sample: {intermittency['n_items_sampled']} items x 10 stores = {n_bottom} bottom series | train {T} days | horizon {H} days",
        '',
        '## Mean WAPE by level',
    ]
    for _, r in summary.iterrows():
        lines.append(f"- {r['method']} / {r['level']}: mean WAPE={r['mean_wape']:.4f}, median={r['median_wape']:.4f} (n={int(r['n_series'])})")
    lines += ['', '## Intermittency']
    for k, v in intermittency.items():
        lines.append(f'- {k}: {v}')
    (OUT / 'evaluation_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print(summary.to_string(index=False))
    print('intermittency', intermittency)


if __name__ == '__main__':
    main()
