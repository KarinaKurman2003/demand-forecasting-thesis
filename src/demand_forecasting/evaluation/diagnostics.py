"""Diagnostics helpers for segment-level forecast evaluation."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from demand_forecasting.evaluation.metrics import evaluate


def _safe_quantile_bins(series: pd.Series, labels: list[str]) -> pd.Series:
    """Quantile-based segmentation with deterministic fallbacks."""
    clean = series.astype(float).fillna(0)
    if clean.nunique() <= 1:
        return pd.Series([labels[0]] * len(clean), index=series.index, dtype="object")

    quantiles = clean.quantile(np.linspace(0, 1, len(labels) + 1)).to_numpy()
    quantiles = np.unique(quantiles)
    if len(quantiles) <= 2:
        median = float(clean.median())
        return pd.Series(
            np.where(clean <= median, labels[0], labels[-1]),
            index=series.index,
            dtype="object",
        )

    used_labels = labels[: len(quantiles) - 1]
    buckets = pd.cut(clean, bins=quantiles, labels=used_labels, include_lowest=True, duplicates="drop")
    return buckets.astype("object").fillna(used_labels[0])


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    values = np.divide(
        num.astype(float),
        den.astype(float),
        out=np.zeros(len(num), dtype=float),
        where=np.abs(den.astype(float)) > 1e-9,
    )
    return pd.Series(values, index=num.index, dtype=float)


def build_diagnostics_frame(
    train: pd.DataFrame,
    test: pd.DataFrame,
    panel: pd.DataFrame,
    horizon: int,
    prediction_columns: Iterable[str],
) -> pd.DataFrame:
    """Attach scenario segments to row-level predictions."""
    diag = test.copy()

    series_stats = (
        train.groupby(["Product Category", "Region"], as_index=False)
        .agg(
            train_mean_qty=("y", "mean"),
            train_zero_share=("y", lambda s: float((pd.Series(s) <= 0).mean())),
            train_mean_discount=("avg_discount_pct", "mean"),
        )
    )
    diag = diag.merge(series_stats, on=["Product Category", "Region"], how="left")

    target_weeks = panel[
        [
            "week_start",
            "Product Category",
            "Region",
            "is_bf_week",
            "is_cm_week",
            "is_xmas_ny_window",
            "avg_discount_pct",
            "promo_order_share",
            "potential_stockout_proxy",
        ]
    ].rename(
        columns={
            "week_start": "forecast_date",
            "is_bf_week": "target_is_bf_week",
            "is_cm_week": "target_is_cm_week",
            "is_xmas_ny_window": "target_is_xmas_ny_window",
            "avg_discount_pct": "target_avg_discount_pct",
            "promo_order_share": "target_promo_order_share",
            "potential_stockout_proxy": "target_stockout_proxy",
        }
    )
    diag = diag.merge(target_weeks, on=["forecast_date", "Product Category", "Region"], how="left")

    diag["target_seasonal_event_flag"] = (
        diag["target_is_bf_week"].fillna(0).astype(int)
        | diag["target_is_cm_week"].fillna(0).astype(int)
        | diag["target_is_xmas_ny_window"].fillna(0).astype(int)
    ).astype(int)

    diag["volume_segment"] = _safe_quantile_bins(
        diag["train_mean_qty"], ["low_volume", "mid_volume", "high_volume"]
    )
    diag["sparsity_segment"] = _safe_quantile_bins(
        diag["train_zero_share"], ["dense", "mixed", "sparse"]
    )
    diag["volatility_segment"] = _safe_quantile_bins(
        diag["qty_cv_12"], ["stable", "medium_volatility", "high_volatility"]
    )

    positive_discount = diag["avg_discount_pct"].fillna(0) > 0
    current_discount_median = float(diag.loc[positive_discount, "avg_discount_pct"].median()) if positive_discount.any() else 0.0
    diag["promo_segment"] = np.where(
        diag["avg_discount_pct"].fillna(0) <= 0,
        "no_promo",
        np.where(diag["avg_discount_pct"].fillna(0) <= current_discount_median, "light_promo", "deep_promo"),
    )

    diag["target_promo_segment"] = np.where(
        diag["target_avg_discount_pct"].fillna(0) <= 0,
        "no_promo",
        np.where(
            diag["target_avg_discount_pct"].fillna(0) <= current_discount_median,
            "light_promo",
            "deep_promo",
        ),
    )

    diag["availability_segment"] = pd.cut(
        diag["availability_rate_12"].fillna(0),
        bins=[-0.01, 0.33, 0.66, 1.0],
        labels=["low_availability", "medium_availability", "high_availability"],
    ).astype("object").fillna("low_availability")

    diag["lifecycle_segment"] = np.where(diag["series_age_weeks"] < 26, "young_series", "mature_series")
    diag["seasonal_segment"] = np.where(
        diag["target_seasonal_event_flag"] > 0, "seasonal_event", "regular_weeks"
    )
    diag["stockout_segment"] = np.where(
        (diag["potential_stockout_proxy"].fillna(0) > 0) | (diag["target_stockout_proxy"].fillna(0) > 0),
        "stockout_risk",
        "normal_availability",
    )

    diag["error_abs"] = (diag["y"] - diag["pred_CatBoost_Tweedie"]).abs()
    diag["error_signed"] = diag["pred_CatBoost_Tweedie"] - diag["y"]
    diag["ape_weight"] = _safe_ratio(diag["error_abs"], diag["y"].abs().replace(0, np.nan)).fillna(0)

    diag["scenario_type"] = np.select(
        [
            diag["stockout_segment"] == "stockout_risk",
            diag["seasonal_segment"] == "seasonal_event",
            diag["target_promo_segment"] != "no_promo",
            diag["sparsity_segment"] == "sparse",
            diag["volatility_segment"] == "high_volatility",
            diag["volume_segment"] == "high_volume",
        ],
        [
            "stockout_risk",
            "seasonal_event",
            "promo_window",
            "sparse_history",
            "volatile_series",
            "high_volume",
        ],
        default="steady_base_case",
    )

    keep_cols = list(dict.fromkeys([*diag.columns.tolist(), *prediction_columns]))
    return diag[keep_cols]


def evaluate_by_segments(
    diag_df: pd.DataFrame,
    prediction_columns: Iterable[str],
    segment_columns: Iterable[str],
) -> pd.DataFrame:
    """Compute error metrics for each model and segment slice."""
    records: list[dict[str, object]] = []

    for pred_col in prediction_columns:
        model_name = pred_col.replace("pred_", "")
        for segment_col in segment_columns:
            for segment_value, group in diag_df.groupby(segment_col, dropna=False):
                if group.empty:
                    continue
                metrics = evaluate(group["y"], group[pred_col])
                records.append(
                    {
                        "model": model_name,
                        "segment": segment_col,
                        "segment_value": str(segment_value),
                        "n_obs": int(len(group)),
                        "actual_sum": float(group["y"].sum()),
                        **metrics,
                    }
                )

    return pd.DataFrame(records).sort_values(["model", "segment", "RMSE", "MAE"]).reset_index(drop=True)


def summarize_segment_extremes(
    segment_metrics: pd.DataFrame,
    model_name: str,
    metric: str = "WAPE",
    top_n: int = 5,
    min_actual_sum: float = 50.0,
    min_obs: int = 25,
) -> pd.DataFrame:
    """Return best/worst segments for a chosen model."""
    filtered = segment_metrics[segment_metrics["model"] == model_name].copy()
    if filtered.empty:
        return filtered

    filtered = filtered[
        filtered["actual_sum"].fillna(0).ge(min_actual_sum) & filtered["n_obs"].fillna(0).ge(min_obs)
    ]
    filtered = filtered[np.isfinite(filtered[metric])]
    if filtered.empty:
        return filtered

    worst = filtered.sort_values(metric, ascending=False).head(top_n).assign(rank_group="worst")
    best = filtered.sort_values(metric, ascending=True).head(top_n).assign(rank_group="best")
    return pd.concat([best, worst], ignore_index=True)
