# Hierarchical demand forecasting (M5 sample)

Sample: 80 items x 10 stores = 800 bottom series | train 1885 days | horizon 28 days

## Mean WAPE by level
- bottom_up / total: mean WAPE=0.1003, median=0.1003 (n=1)
- mint_shrink / total: mean WAPE=0.1245, median=0.1245 (n=1)
- top_down / total: mean WAPE=0.0704, median=0.0704 (n=1)
- bottom_up / state: mean WAPE=0.1240, median=0.1160 (n=3)
- mint_shrink / state: mean WAPE=0.1398, median=0.1426 (n=3)
- top_down / state: mean WAPE=0.1636, median=0.1443 (n=3)
- bottom_up / store: mean WAPE=0.1724, median=0.1576 (n=10)
- mint_shrink / store: mean WAPE=0.2008, median=0.1575 (n=10)
- top_down / store: mean WAPE=0.2088, median=0.1925 (n=10)
- bottom_up / bottom_item_store: mean WAPE=1.5817, median=1.1537 (n=800)
- mint_shrink / bottom_item_store: mean WAPE=3.7130, median=1.6256 (n=800)
- top_down / bottom_item_store: mean WAPE=1.8806, median=1.1034 (n=800)

## Intermittency
- n_bottom_series: 800
- n_items_sampled: 80
- zero_share_mean: 0.681118700265252
- zero_share_median: 0.7289124668435013
- pct_series_intermittent_adi_gt_1_32: 0.95875
- pct_series_over_30pct_zero: 0.92875
