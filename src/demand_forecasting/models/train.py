"""Train and evaluate forecasting models (direct multi-step).

Default setup trains H-week-ahead demand forecasts on a weekly category-region panel.

Usage:
    python -m demand_forecasting.models.train --horizon 4 --test-weeks 26

Outputs:
    results/metrics/metrics_h{H}_overall.csv
    results/diagnostics/predictions_h{H}.csv
    results/diagnostics/segment_metrics_h{H}.csv
    results/diagnostics/feature_importance_h{H}.csv
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

# Root cause: when running as script (not module), src/ isn't in Python path
# Fix: add src/ to path so demand_forecasting package can be imported
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from demand_forecasting.evaluation.diagnostics import (
    build_diagnostics_frame,
    evaluate_by_segments,
    summarize_segment_extremes,
)
from demand_forecasting.evaluation.metrics import evaluate


def make_supervised(panel: pd.DataFrame, horizon: int, target_col: str = "qty") -> pd.DataFrame:
    df = panel.sort_values(["Product Category", "Region", "week_start"]).copy()
    df["y"] = df.groupby(["Product Category", "Region"])[target_col].shift(-horizon)
    df["forecast_date"] = df["week_start"] + pd.Timedelta(days=7 * horizon)
    df = df.dropna(subset=["y"])
    return df


def seasonal_lookup_prediction(
    lookup: dict[tuple[str, str, pd.Timestamp], float], test_frame: pd.DataFrame
) -> np.ndarray:
    """Seasonal baseline using the same week one year earlier."""
    preds: list[float] = []
    for _, row in test_frame[["Product Category", "Region", "forecast_date"]].iterrows():
        past_date = row["forecast_date"] - pd.Timedelta(days=364)
        preds.append(float(lookup.get((row["Product Category"], row["Region"], past_date), 0.0)))
    return np.maximum(np.asarray(preds, dtype=float), 0.0)


def save_forecast_examples(
    predictions: pd.DataFrame,
    best_model_name: str,
    out_path: Path,
    n_rows: int = 200,
) -> None:
    """Save a compact forecast sample for qualitative inspection."""
    prediction_col = f"pred_{best_model_name}"
    keep = [
        "week_start",
        "forecast_date",
        "Product Category",
        "Region",
        "qty",
        "y",
        prediction_col,
        "scenario_type",
        "promo_segment",
        "availability_segment",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    predictions[keep].head(n_rows).to_csv(out_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train forecasting models")
    parser.add_argument("--mart-path", type=str, default="data/marts/mart_weekly_cat_region.csv")
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--test-weeks", type=int, default=26)
    parser.add_argument("--out-dir", type=str, default="results/metrics")
    parser.add_argument("--diagnostics-dir", type=str, default="results/diagnostics")
    parser.add_argument("--forecasts-dir", type=str, default="results/forecasts")
    args = parser.parse_args()

    mart_path = Path(args.mart_path)
    out_dir = Path(args.out_dir)
    diagnostics_dir = Path(args.diagnostics_dir)
    forecasts_dir = Path(args.forecasts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    forecasts_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(mart_path, parse_dates=["week_start"])
    sup = make_supervised(panel, horizon=args.horizon, target_col="qty")

    max_fd = sup["forecast_date"].max()
    test_start = max_fd - pd.Timedelta(days=7 * (args.test_weeks - 1))

    train = sup[sup["forecast_date"] < test_start].copy()
    test = sup[sup["forecast_date"] >= test_start].copy()

    feature_cols = [c for c in sup.columns if c not in ["week_start", "forecast_date", "y"]]
    X_train, y_train = train[feature_cols], train["y"].values
    X_test, y_test = test[feature_cols], test["y"].values

    lookup = (
        panel.set_index(["Product Category", "Region", "week_start"])["qty"].astype(float).to_dict()
    )

    pred_naive = np.maximum(X_test["qty"].values, 0)
    pred_ma4 = np.maximum(X_test["qty_roll_mean_4"].values, 0)
    pred_seasonal = seasonal_lookup_prediction(lookup, test)

    results = {
        "Baseline_Naive": evaluate(y_test, pred_naive),
        "Baseline_MA4": evaluate(y_test, pred_ma4),
        "Baseline_Seasonal52": evaluate(y_test, pred_seasonal),
    }

    prediction_frame = test.copy()
    prediction_frame["pred_Baseline_Naive"] = pred_naive
    prediction_frame["pred_Baseline_MA4"] = pred_ma4
    prediction_frame["pred_Baseline_Seasonal52"] = pred_seasonal

    cat_features = ["Product Category", "Region"]
    cat = CatBoostRegressor(
        iterations=800,
        learning_rate=0.1,
        depth=6,
        loss_function="Tweedie:variance_power=1.3",
        random_seed=42,
        verbose=False,
    )
    cat.fit(X_train, y_train, cat_features=cat_features)
    pred_cat = np.maximum(cat.predict(X_test), 0)
    results["CatBoost_Tweedie"] = evaluate(y_test, pred_cat)
    prediction_frame["pred_CatBoost_Tweedie"] = pred_cat

    categorical_cols = ["Product Category", "Region"]
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", SimpleImputer(strategy="constant", fill_value=0), numeric_cols),
        ]
    )

    lgbm = LGBMRegressor(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=4,
    )
    lgbm_pipe = Pipeline(steps=[("preprocess", preprocess), ("model", lgbm)])
    lgbm_pipe.fit(X_train, y_train)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
            category=UserWarning,
        )
        pred_lgbm = np.maximum(lgbm_pipe.predict(X_test), 0)
    results["LightGBM"] = evaluate(y_test, pred_lgbm)
    prediction_frame["pred_LightGBM"] = pred_lgbm

    xgb = XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=4,
    )
    xgb_pipe = Pipeline(steps=[("preprocess", preprocess), ("model", xgb)])
    xgb_pipe.fit(X_train, y_train)
    pred_xgb = np.maximum(xgb_pipe.predict(X_test), 0)
    results["XGBoost"] = evaluate(y_test, pred_xgb)
    prediction_frame["pred_XGBoost"] = pred_xgb

    overall_metrics = pd.DataFrame(results).T.sort_values(["MAE", "RMSE", "WAPE"])
    out_path = out_dir / f"metrics_h{args.horizon}_overall.csv"
    overall_metrics.to_csv(out_path, index_label="model")

    prediction_columns = [c for c in prediction_frame.columns if c.startswith("pred_")]
    diagnostics_frame = build_diagnostics_frame(
        train=train,
        test=prediction_frame,
        panel=panel,
        horizon=args.horizon,
        prediction_columns=prediction_columns,
    )

    segment_columns = [
        "Product Category",
        "Region",
        "volume_segment",
        "sparsity_segment",
        "promo_segment",
        "target_promo_segment",
        "availability_segment",
        "volatility_segment",
        "lifecycle_segment",
        "seasonal_segment",
        "stockout_segment",
        "scenario_type",
    ]
    segment_metrics = evaluate_by_segments(diagnostics_frame, prediction_columns, segment_columns)
    best_model_name = str(overall_metrics.index[0])
    segment_extremes = summarize_segment_extremes(segment_metrics, best_model_name)

    predictions_out = diagnostics_dir / f"predictions_h{args.horizon}.csv"
    segments_out = diagnostics_dir / f"segment_metrics_h{args.horizon}.csv"
    extremes_out = diagnostics_dir / f"segment_extremes_h{args.horizon}.csv"
    feature_importance_out = diagnostics_dir / f"feature_importance_h{args.horizon}.csv"

    diagnostics_frame.to_csv(predictions_out, index=False)
    segment_metrics.to_csv(segments_out, index=False)
    segment_extremes.to_csv(extremes_out, index=False)

    feature_importance = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": cat.get_feature_importance(),
        }
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(feature_importance_out, index=False)

    save_forecast_examples(
        predictions=diagnostics_frame,
        best_model_name=best_model_name,
        out_path=forecasts_dir / f"forecast_examples_h{args.horizon}.csv",
    )

    print(f"Saved: {out_path}")
    print(f"Saved: {predictions_out}")
    print(f"Saved: {segments_out}")
    print(f"Saved: {feature_importance_out}")


if __name__ == "__main__":
    main()
