# Demand Forecasting on a Weekly Category-Region Panel

This repository contains a reproducible demand-forecasting pipeline for weekly retail data aggregated at the `product category × region` level.

The current revision extends the baseline project with safer feature engineering, richer commercial signals and segment-level error diagnostics, so the output is no longer limited to one overall metric table.

## What Was Improved

- Added explicit leakage checks for lag, rolling and hierarchy-derived features.
- Added availability proxies: rolling availability rate, zero-sales streak and a stockout-risk proxy.
- Expanded price and promotion signals with lagged, rolling, volatility, ratio and trend features.
- Added hierarchy-aware features using category, region and global aggregates.
- Added diagnostics by category, region, promo, sparsity, volatility, seasonality and stockout-risk scenarios.
- Added row-level prediction exports, segment metric tables and CatBoost feature-importance exports.

## Important Limitation

The source data contains `Product Name`, `Product Category` and `Region`, but it does not contain true store-level inventory or on-shelf availability.

Because of that:

- stockout handling is implemented as a proxy, not as real inventory control;
- hierarchy enhancement is partial: category, region and global levels are covered, but not a full SKU-category-store hierarchy;
- inference-time protections for unexpected inputs are documented as production follow-up work.

## Repository Structure

```text
demand_forecasting_example/
├─ data/
│  ├─ raw/
│  ├─ interim/
│  └─ marts/
├─ src/
│  └─ demand_forecasting/
│     ├─ data/build_mart.py
│     ├─ evaluation/metrics.py
│     ├─ evaluation/diagnostics.py
│     └─ models/train.py
├─ tools/
│  ├─ run_full_pipeline.py
│  ├─ visualize_results.py
│  └─ generate_html_report.py
├─ results/ # generated automatically
│  ├─ metrics/
│  ├─ forecasts/
│  └─ diagnostics/
├─ reports/ # generated automatically
│  ├─ figures/ # generated automatically
│  └─ forecast_report.html # generated automatically
└─ notebooks/
```

## Quick Start

From the project root:

```bash
python -m pip install -r requirements.txt
python tools/run_full_pipeline.py
```

This will:

1. build the weekly mart;
2. validate that leakage-sensitive features are built only from history;
3. train models for horizons `1, 2, 4, 8`;
4. export overall and segment-level metrics;
5. create figures;
6. generate an HTML report.

## Step-By-Step Run

### 1. Build the mart

```bash
python src/demand_forecasting/data/build_mart.py \
  --raw-path data/raw/amazon_sales_dataset_2019_2024_corrected.xlsx \
  --output-path data/marts/mart_weekly_cat_region.csv \
  --diagnostics-dir results/diagnostics
```

### 2. Train one horizon

```bash
python src/demand_forecasting/models/train.py \
  --mart-path data/marts/mart_weekly_cat_region.csv \
  --horizon 4 \
  --test-weeks 26 \
  --out-dir results/metrics \
  --diagnostics-dir results/diagnostics \
  --forecasts-dir results/forecasts
```

### 3. Build figures

```bash
python tools/visualize_results.py
```

### 4. Build the HTML report

```bash
python tools/generate_html_report.py
```

## Main Outputs

- `results/metrics/metrics_h*_overall.csv`: overall metrics by model and horizon.
- `results/diagnostics/leakage_report.csv`: validation report for leakage-sensitive features.
- `results/diagnostics/predictions_h*.csv`: row-level predictions with scenario labels.
- `results/diagnostics/segment_metrics_h*.csv`: metrics by category, region and scenario segment.
- `results/diagnostics/feature_importance_h*.csv`: CatBoost feature importances.
- `reports/figures/`: publication-ready figures.
- `reports/forecast_report.html`: consolidated report.

## Metrics

The evaluation uses:

- `MAE`
- `RMSE`
- `sMAPE`
- `WAPE`

The holdout is a strict out-of-sample window of the last 26 forecast weeks.

## Segment Diagnostics

The pipeline now produces diagnostics by:

- product category;
- region;
- volume segment;
- sparse vs dense demand histories;
- current and target promo intensity;
- volatility regime;
- lifecycle segment;
- seasonal event periods;
- stockout-risk proxy;
- consolidated scenario type.

## Notes

This repository contains only the code and data required to reproduce the results.

All thesis documents and review materials are stored separately and are not included in this repository.
