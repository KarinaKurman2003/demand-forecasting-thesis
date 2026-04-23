"""Evaluation metrics for intermittent demand forecasting.

The project uses a small set of widely used error measures:

- MAE: Mean Absolute Error
- RMSE: Root Mean Squared Error
- sMAPE: Symmetric Mean Absolute Percentage Error (bounded, handles scale)
- WAPE: Weighted Absolute Percentage Error (business-friendly, weight by volume)

Note:
MAPE is not used as a primary metric because the dataset contains many zero-demand
weeks, making MAPE undefined or unstable.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def smape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    out = np.zeros_like(denom, dtype=float)
    mask = denom != 0
    out[mask] = 2.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]
    return float(np.mean(out))


def wape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def rmse(y_true, y_pred) -> float:
    # Root cause: sklearn's mean_squared_error 'squared' parameter
    # was removed in newer versions. Fix: compute RMSE manually.
    mse = float(mean_squared_error(y_true, y_pred))
    return float(np.sqrt(mse))


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "WAPE": wape(y_true, y_pred),
    }
