"""Build a weekly category-region data mart.

This script:
1) Reads the raw transactional dataset.
2) Aggregates orders to weekly granularity by (Product Category, Region).
3) Fills missing weeks with zeros to obtain a regular panel.
4) Adds calendar, promotion, availability, hierarchy and trend features.
5) Validates that lag/rolling features are leakage-safe.

Outputs:
- data/marts/mart_weekly_cat_region.csv
- results/diagnostics/leakage_report.csv

Design principles:
- No target leakage: all lag/rolling features use only past information.
- Reproducible: deterministic transformations, no randomness.
"""

from __future__ import annotations

import argparse
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MartConfig:
    raw_path: Path
    output_path: Path
    diagnostics_dir: Path
    freq: str = "W-MON"  # weekly frequency, Monday as week start
    lags: tuple[int, ...] = (1, 2, 4, 8, 13, 26, 52)
    roll_windows: tuple[int, ...] = (4, 8, 12, 26)
    hierarchy_windows: tuple[int, ...] = (4, 12)
    availability_windows: tuple[int, ...] = (4, 8, 12)
    min_nonzero_baseline: float = 1e-6


def black_friday_date(year: int) -> dt.date:
    """Black Friday = day after the 4th Thursday of November (US convention)."""
    nov1 = dt.date(year, 11, 1)
    first_thu_offset = (3 - nov1.weekday()) % 7  # Thursday=3
    first_thu = nov1 + dt.timedelta(days=first_thu_offset)
    fourth_thu = first_thu + dt.timedelta(days=21)
    return fourth_thu + dt.timedelta(days=1)


def cyber_monday_date(year: int) -> dt.date:
    """Cyber Monday = Monday after Thanksgiving (approx. 3 days after Black Friday)."""
    return black_friday_date(year) + dt.timedelta(days=3)


def week_start(ts: pd.Timestamp) -> pd.Timestamp:
    """Normalize a date to Monday week start."""
    return ts - pd.Timedelta(days=int(ts.weekday()))


def compute_promo_flags(weeks: pd.Series) -> pd.DataFrame:
    years = sorted(set(weeks.dt.year.tolist()) | {weeks.dt.year.max() + 1})
    bf_weeks = set()
    cm_weeks = set()
    for y in years:
        bf = pd.Timestamp(black_friday_date(y))
        cm = pd.Timestamp(cyber_monday_date(y))
        bf_weeks.add(week_start(bf))
        cm_weeks.add(week_start(cm))

    is_bf = weeks.isin(bf_weeks).astype(int)
    is_cm = weeks.isin(cm_weeks).astype(int)

    # Xmas/NY window: overlap with Dec 15 .. Jan 7 (next year)
    def overlaps_xmas_ny(ws: pd.Timestamp) -> int:
        start = pd.Timestamp(dt.date(ws.year, 12, 15))
        end = pd.Timestamp(dt.date(ws.year + 1, 1, 7))
        we = ws + pd.Timedelta(days=6)
        return int((ws <= end) and (we >= start))

    is_xmas = weeks.apply(overlaps_xmas_ny).astype(int)

    return pd.DataFrame(
        {
            "is_bf_week": is_bf,
            "is_cm_week": is_cm,
            "is_xmas_ny_window": is_xmas,
        }
    )


def load_raw_dataset(path: Path) -> pd.DataFrame:
    """Load the raw dataset based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported raw file format: {path}")


def safe_ratio(num: pd.Series, den: pd.Series, default: float = 0.0) -> pd.Series:
    """Division with protection against zeros and infinities."""
    ratio = np.divide(
        num.astype(float),
        den.astype(float),
        out=np.full(len(num), default, dtype=float),
        where=np.abs(den.astype(float)) > 1e-9,
    )
    return pd.Series(ratio, index=num.index, dtype=float)


def compute_zero_streak(values: pd.Series) -> pd.Series:
    """Length of the current zero-demand streak."""
    streaks: list[int] = []
    current = 0
    for value in values.fillna(0).to_numpy():
        if value <= 0:
            current += 1
        else:
            current = 0
        streaks.append(current)
    return pd.Series(streaks, index=values.index, dtype=float)


def compute_shifted_rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return series.shift(1).rolling(window=window, min_periods=1).mean()


def compute_shifted_rolling_std(series: pd.Series, window: int) -> pd.Series:
    return series.shift(1).rolling(window=window, min_periods=2).std(ddof=0)


def add_group_rolling_features(
    panel: pd.DataFrame,
    group_cols: list[str],
    source_col: str,
    prefix: str,
    windows: tuple[int, ...],
) -> pd.DataFrame:
    grouped = panel.groupby(group_cols, sort=False)[source_col]
    for window in windows:
        panel[f"{prefix}_roll_mean_{window}"] = (
            grouped.apply(lambda s: compute_shifted_rolling_mean(s, window))
            .reset_index(level=group_cols, drop=True)
        )
        panel[f"{prefix}_roll_std_{window}"] = (
            grouped.apply(lambda s: compute_shifted_rolling_std(s, window))
            .reset_index(level=group_cols, drop=True)
        )
    return panel


def add_hierarchy_features(panel: pd.DataFrame, cfg: MartConfig) -> pd.DataFrame:
    """Add category, region and global aggregates as hierarchy-aware covariates."""
    by_week_category = (
        panel.groupby(["week_start", "Product Category"], as_index=False)
        .agg(category_qty=("qty", "sum"), category_sales=("total_sales", "sum"))
    )
    by_week_region = (
        panel.groupby(["week_start", "Region"], as_index=False)
        .agg(region_qty=("qty", "sum"), region_sales=("total_sales", "sum"))
    )
    by_week_global = (
        panel.groupby(["week_start"], as_index=False)
        .agg(global_qty=("qty", "sum"), global_sales=("total_sales", "sum"))
    )

    panel = panel.merge(by_week_category, on=["week_start", "Product Category"], how="left")
    panel = panel.merge(by_week_region, on=["week_start", "Region"], how="left")
    panel = panel.merge(by_week_global, on=["week_start"], how="left")

    panel["series_share_of_category_qty"] = safe_ratio(panel["qty"], panel["category_qty"])
    panel["series_share_of_region_qty"] = safe_ratio(panel["qty"], panel["region_qty"])
    panel["series_share_of_global_qty"] = safe_ratio(panel["qty"], panel["global_qty"])

    category_roll = by_week_category.sort_values(["Product Category", "week_start"]).copy()
    region_roll = by_week_region.sort_values(["Region", "week_start"]).copy()
    global_roll = by_week_global.sort_values(["week_start"]).copy()

    for window in cfg.hierarchy_windows:
        category_roll[f"category_qty_roll_mean_{window}"] = (
            category_roll.groupby(["Product Category"], sort=False)["category_qty"]
            .apply(lambda s: compute_shifted_rolling_mean(s, window))
            .reset_index(level=["Product Category"], drop=True)
        )
        region_roll[f"region_qty_roll_mean_{window}"] = (
            region_roll.groupby(["Region"], sort=False)["region_qty"]
            .apply(lambda s: compute_shifted_rolling_mean(s, window))
            .reset_index(level=["Region"], drop=True)
        )
        global_roll[f"global_qty_roll_mean_{window}"] = compute_shifted_rolling_mean(
            global_roll["global_qty"], window
        )

    category_roll["category_trend_4_12"] = safe_ratio(
        category_roll["category_qty_roll_mean_4"], category_roll["category_qty_roll_mean_12"]
    ) - 1.0
    region_roll["region_trend_4_12"] = safe_ratio(
        region_roll["region_qty_roll_mean_4"], region_roll["region_qty_roll_mean_12"]
    ) - 1.0
    global_roll["global_trend_4_12"] = safe_ratio(
        global_roll["global_qty_roll_mean_4"], global_roll["global_qty_roll_mean_12"]
    ) - 1.0

    panel = panel.merge(
        category_roll[
            [
                "week_start",
                "Product Category",
                "category_qty_roll_mean_4",
                "category_qty_roll_mean_12",
                "category_trend_4_12",
            ]
        ],
        on=["week_start", "Product Category"],
        how="left",
    )
    panel = panel.merge(
        region_roll[
            [
                "week_start",
                "Region",
                "region_qty_roll_mean_4",
                "region_qty_roll_mean_12",
                "region_trend_4_12",
            ]
        ],
        on=["week_start", "Region"],
        how="left",
    )
    panel = panel.merge(
        global_roll[
            [
                "week_start",
                "global_qty_roll_mean_4",
                "global_qty_roll_mean_12",
                "global_trend_4_12",
            ]
        ],
        on=["week_start"],
        how="left",
    )
    return panel


def validate_no_leakage(panel: pd.DataFrame, cfg: MartConfig) -> pd.DataFrame:
    """Verify that lagged and rolling features use only historical data."""
    series_group = panel.groupby(["Product Category", "Region"], sort=False)
    checks: list[dict[str, float | str | bool]] = []

    def register_check(feature_name: str, actual: pd.Series, expected: pd.Series) -> None:
        diff = (actual.fillna(0) - expected.fillna(0)).abs()
        checks.append(
            {
                "feature_name": feature_name,
                "passed": bool(diff.max() <= 1e-9),
                "max_abs_diff": float(diff.max()),
            }
        )

    for lag in cfg.lags:
        register_check(
            f"qty_lag_{lag}",
            panel[f"qty_lag_{lag}"],
            series_group["qty"].shift(lag).fillna(0),
        )
        register_check(
            f"sales_lag_{lag}",
            panel[f"sales_lag_{lag}"],
            series_group["total_sales"].shift(lag).fillna(0),
        )
        register_check(
            f"price_lag_{lag}",
            panel[f"price_lag_{lag}"],
            series_group["avg_unit_price"].shift(lag).fillna(0),
        )
        register_check(
            f"discount_lag_{lag}",
            panel[f"discount_lag_{lag}"],
            series_group["avg_discount_pct"].shift(lag).fillna(0),
        )

    for window in cfg.roll_windows:
        register_check(
            f"qty_roll_mean_{window}",
            panel[f"qty_roll_mean_{window}"],
            series_group["qty"]
            .apply(lambda s: compute_shifted_rolling_mean(s, window))
            .reset_index(level=[0, 1], drop=True)
            .fillna(0),
        )
        register_check(
            f"sales_roll_mean_{window}",
            panel[f"sales_roll_mean_{window}"],
            series_group["total_sales"]
            .apply(lambda s: compute_shifted_rolling_mean(s, window))
            .reset_index(level=[0, 1], drop=True)
            .fillna(0),
        )
        register_check(
            f"price_roll_mean_{window}",
            panel[f"price_roll_mean_{window}"],
            series_group["avg_unit_price"]
            .apply(lambda s: compute_shifted_rolling_mean(s, window))
            .reset_index(level=[0, 1], drop=True)
            .fillna(0),
        )
        register_check(
            f"discount_roll_mean_{window}",
            panel[f"discount_roll_mean_{window}"],
            series_group["avg_discount_pct"]
            .apply(lambda s: compute_shifted_rolling_mean(s, window))
            .reset_index(level=[0, 1], drop=True)
            .fillna(0),
        )

    for window in cfg.availability_windows:
        register_check(
            f"availability_rate_{window}",
            panel[f"availability_rate_{window}"],
            series_group["has_sales"]
            .apply(lambda s: compute_shifted_rolling_mean(s, window))
            .reset_index(level=[0, 1], drop=True)
            .fillna(0),
        )

    category_roll = (
        panel.groupby(["week_start", "Product Category"], as_index=False)
        .agg(category_qty=("category_qty", "first"))
        .sort_values(["Product Category", "week_start"])
    )
    region_roll = (
        panel.groupby(["week_start", "Region"], as_index=False)
        .agg(region_qty=("region_qty", "first"))
        .sort_values(["Region", "week_start"])
    )
    global_roll = (
        panel.groupby(["week_start"], as_index=False)
        .agg(global_qty=("global_qty", "first"))
        .sort_values(["week_start"])
    )

    for window in cfg.hierarchy_windows:
        category_roll[f"category_qty_roll_mean_{window}_expected"] = (
            category_roll.groupby(["Product Category"], sort=False)["category_qty"]
            .apply(lambda s: compute_shifted_rolling_mean(s, window))
            .reset_index(level=["Product Category"], drop=True)
            .fillna(0)
        )
        region_roll[f"region_qty_roll_mean_{window}_expected"] = (
            region_roll.groupby(["Region"], sort=False)["region_qty"]
            .apply(lambda s: compute_shifted_rolling_mean(s, window))
            .reset_index(level=["Region"], drop=True)
            .fillna(0)
        )
        global_roll[f"global_qty_roll_mean_{window}_expected"] = compute_shifted_rolling_mean(
            global_roll["global_qty"], window
        ).fillna(0)

        panel_category = panel.merge(
            category_roll[["week_start", "Product Category", f"category_qty_roll_mean_{window}_expected"]],
            on=["week_start", "Product Category"],
            how="left",
        )
        register_check(
            f"category_qty_roll_mean_{window}",
            panel_category[f"category_qty_roll_mean_{window}"],
            panel_category[f"category_qty_roll_mean_{window}_expected"],
        )

        panel_region = panel.merge(
            region_roll[["week_start", "Region", f"region_qty_roll_mean_{window}_expected"]],
            on=["week_start", "Region"],
            how="left",
        )
        register_check(
            f"region_qty_roll_mean_{window}",
            panel_region[f"region_qty_roll_mean_{window}"],
            panel_region[f"region_qty_roll_mean_{window}_expected"],
        )

        panel_global = panel.merge(
            global_roll[["week_start", f"global_qty_roll_mean_{window}_expected"]],
            on=["week_start"],
            how="left",
        )
        register_check(
            f"global_qty_roll_mean_{window}",
            panel_global[f"global_qty_roll_mean_{window}"],
            panel_global[f"global_qty_roll_mean_{window}_expected"],
        )

    return pd.DataFrame(checks)


def build_weekly_panel(df: pd.DataFrame, cfg: MartConfig) -> pd.DataFrame:
    df = df.copy()
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["week_start"] = df["Order Date"] - pd.to_timedelta(df["Order Date"].dt.weekday, unit="D")
    df["promo_flag"] = (df["Discount (%)"].fillna(0) > 0).astype(int)
    df["completed_flag"] = (df["Order Status"] == "Completed").astype(int)
    df["cancelled_flag"] = (df["Order Status"] == "Cancelled").astype(int)
    df["returned_flag"] = (df["Order Status"] == "Returned").astype(int)

    weekly = (
        df.groupby(["week_start", "Product Category", "Region"])
        .agg(
            orders=("Order ID", "nunique"),
            qty=("Quantity Sold", "sum"),
            total_sales=("Total Sales", "sum"),
            total_profit=("Profit Margin", "sum"),
            avg_discount_pct=("Discount (%)", "mean"),
            avg_unit_price=("Unit Price", "mean"),
            promo_order_share=("promo_flag", "mean"),
            unique_products_sold=("Product Name", "nunique"),
            unique_customers=("Customer ID", "nunique"),
            completed_share=("completed_flag", "mean"),
            cancelled_share=("cancelled_flag", "mean"),
            returned_share=("returned_flag", "mean"),
        )
        .reset_index()
    )

    # Regularize the time axis: fill missing weeks with zeros per series
    all_weeks = pd.date_range(weekly["week_start"].min(), weekly["week_start"].max(), freq=cfg.freq)
    cats = sorted(df["Product Category"].unique())
    regs = sorted(df["Region"].unique())

    full_index = pd.MultiIndex.from_product([all_weeks, cats, regs], names=["week_start", "Product Category", "Region"])
    panel = weekly.set_index(["week_start", "Product Category", "Region"]).reindex(full_index).reset_index()

    for col in ["orders", "qty", "total_sales", "total_profit", "unique_products_sold", "unique_customers"]:
        panel[col] = panel[col].fillna(0)

    panel["avg_discount_pct"] = panel["avg_discount_pct"].fillna(0)
    panel["avg_unit_price"] = panel["avg_unit_price"].fillna(0)
    panel["promo_order_share"] = panel["promo_order_share"].fillna(0)
    panel["completed_share"] = panel["completed_share"].fillna(0)
    panel["cancelled_share"] = panel["cancelled_share"].fillna(0)
    panel["returned_share"] = panel["returned_share"].fillna(0)
    panel["has_sales"] = (panel["orders"] > 0).astype(int)
    panel["margin_pct"] = np.where(panel["total_sales"] > 0, panel["total_profit"] / panel["total_sales"] * 100.0, 0.0)
    panel["zero_sales_week"] = (panel["qty"] <= 0).astype(int)
    panel["discount_depth"] = panel["avg_discount_pct"].clip(lower=0)
    panel["net_unit_revenue"] = safe_ratio(panel["total_sales"], panel["qty"], default=0.0)

    # Calendar features
    panel["year"] = panel["week_start"].dt.year
    panel["weekofyear"] = panel["week_start"].dt.isocalendar().week.astype(int)
    panel["month"] = panel["week_start"].dt.month
    panel["quarter"] = panel["week_start"].dt.quarter

    promo = compute_promo_flags(panel["week_start"])
    panel = pd.concat([panel, promo], axis=1)
    panel["seasonal_event_flag"] = (
        panel["is_bf_week"] | panel["is_cm_week"] | panel["is_xmas_ny_window"]
    ).astype(int)

    # Series-level lag, rolling and hierarchy features
    panel = panel.sort_values(["Product Category", "Region", "week_start"]).reset_index(drop=True)

    series_group = panel.groupby(["Product Category", "Region"], sort=False)
    for lag in cfg.lags:
        panel[f"qty_lag_{lag}"] = series_group["qty"].shift(lag)
        panel[f"sales_lag_{lag}"] = series_group["total_sales"].shift(lag)
        panel[f"price_lag_{lag}"] = series_group["avg_unit_price"].shift(lag)
        panel[f"discount_lag_{lag}"] = series_group["avg_discount_pct"].shift(lag)

    panel = add_group_rolling_features(panel, ["Product Category", "Region"], "qty", "qty", cfg.roll_windows)
    panel = add_group_rolling_features(panel, ["Product Category", "Region"], "total_sales", "sales", cfg.roll_windows)
    panel = add_group_rolling_features(panel, ["Product Category", "Region"], "avg_unit_price", "price", cfg.roll_windows)
    panel = add_group_rolling_features(panel, ["Product Category", "Region"], "avg_discount_pct", "discount", cfg.roll_windows)

    for window in cfg.availability_windows:
        panel[f"availability_rate_{window}"] = (
            series_group["has_sales"]
            .apply(lambda s: compute_shifted_rolling_mean(s, window))
            .reset_index(level=[0, 1], drop=True)
        )

    panel["zero_sales_streak"] = (
        series_group["qty"].apply(compute_zero_streak).reset_index(level=[0, 1], drop=True)
    )
    panel["series_age_weeks"] = series_group.cumcount() + 1
    panel["potential_stockout_proxy"] = (
        (panel["qty"] <= cfg.min_nonzero_baseline)
        & (panel["qty_roll_mean_12"] > 0)
        & (panel["availability_rate_12"] >= 0.5)
    ).astype(int)

    panel["qty_trend_4_12"] = safe_ratio(panel["qty_roll_mean_4"], panel["qty_roll_mean_12"]) - 1.0
    panel["sales_trend_4_12"] = safe_ratio(panel["sales_roll_mean_4"], panel["sales_roll_mean_12"]) - 1.0
    panel["price_trend_4_12"] = safe_ratio(panel["price_roll_mean_4"], panel["price_roll_mean_12"]) - 1.0
    panel["discount_trend_4_12"] = safe_ratio(panel["discount_roll_mean_4"], panel["discount_roll_mean_12"]) - 1.0

    panel["qty_vs_roll_mean_8"] = safe_ratio(panel["qty"], panel["qty_roll_mean_8"])
    panel["sales_vs_roll_mean_8"] = safe_ratio(panel["total_sales"], panel["sales_roll_mean_8"])
    panel["price_vs_roll_mean_8"] = safe_ratio(panel["avg_unit_price"], panel["price_roll_mean_8"])
    panel["discount_vs_roll_mean_8"] = safe_ratio(panel["avg_discount_pct"], panel["discount_roll_mean_8"])
    panel["qty_cv_12"] = safe_ratio(panel["qty_roll_std_12"], panel["qty_roll_mean_12"])
    panel["sales_cv_12"] = safe_ratio(panel["sales_roll_std_12"], panel["sales_roll_mean_12"])
    panel = panel.copy()
    panel["promo_intensity_8"] = panel["discount_roll_mean_8"]
    panel["promo_frequency_8"] = (
        series_group["promo_order_share"]
        .apply(lambda s: compute_shifted_rolling_mean(s, 8))
        .reset_index(level=[0, 1], drop=True)
    )

    panel = add_hierarchy_features(panel, cfg)
    panel = panel.copy()

    feature_like_cols = [
        c
        for c in panel.columns
        if (
            "lag_" in c
            or "roll_" in c
            or c.endswith("_trend_4_12")
            or c.endswith("_vs_roll_mean_8")
            or c.endswith("_cv_12")
            or c.startswith("availability_rate_")
            or c in {"zero_sales_streak", "potential_stockout_proxy", "category_qty", "category_sales", "region_qty", "region_sales", "global_qty", "global_sales", "series_share_of_category_qty", "series_share_of_region_qty", "series_share_of_global_qty", "promo_frequency_8"}
        )
    ]
    panel[feature_like_cols] = panel[feature_like_cols].fillna(0)

    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Build weekly category-region data mart")
    parser.add_argument("--raw-path", type=str, default="data/raw/amazon_sales_dataset_2019_2024_corrected.xlsx")
    parser.add_argument("--output-path", type=str, default="data/marts/mart_weekly_cat_region.csv")
    parser.add_argument("--diagnostics-dir", type=str, default="results/diagnostics")
    args = parser.parse_args()

    cfg = MartConfig(
        raw_path=Path(args.raw_path),
        output_path=Path(args.output_path),
        diagnostics_dir=Path(args.diagnostics_dir),
    )

    df = load_raw_dataset(cfg.raw_path)
    panel = build_weekly_panel(df, cfg)
    leakage_report = validate_no_leakage(panel, cfg)

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.diagnostics_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(cfg.output_path, index=False)
    leakage_report.to_csv(cfg.diagnostics_dir / "leakage_report.csv", index=False)

    if not leakage_report["passed"].all():
        failed = leakage_report.loc[~leakage_report["passed"], "feature_name"].tolist()
        raise RuntimeError(f"Leakage validation failed for features: {failed}")

    print(f"Saved: {cfg.output_path} (rows={len(panel)})")
    print(f"Saved: {cfg.diagnostics_dir / 'leakage_report.csv'}")


if __name__ == "__main__":
    main()
