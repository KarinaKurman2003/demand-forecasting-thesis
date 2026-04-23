"""Create project visualizations, including segment diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.style.use("ggplot")
plt.rcParams["figure.figsize"] = (14, 8)
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#17becf", "#bcbd22"]


def load_all_metrics(metrics_dir: Path, horizons: list[int]) -> pd.DataFrame | None:
    all_results = []
    for horizon in horizons:
        metrics_path = metrics_dir / f"metrics_h{horizon}_overall.csv"
        if metrics_path.exists():
            df = pd.read_csv(metrics_path)
            df["horizon"] = horizon
            all_results.append(df)
    return pd.concat(all_results, ignore_index=True) if all_results else None


def plot_metrics_comparison(df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Model comparison by forecasting metric", fontsize=18, fontweight="bold", y=0.995)

    metrics = ["MAE", "RMSE", "sMAPE", "WAPE"]
    for idx, metric in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        pivot = df.pivot(index="model", columns="horizon", values=metric)
        pivot.plot(kind="bar", ax=ax, color=COLORS[: len(pivot.columns)], width=0.8)

        ax.set_title(f"{metric} by horizon", fontsize=14, fontweight="bold", pad=10)
        ax.set_xlabel("Model", fontsize=12, fontweight="bold")
        ax.set_ylabel(metric, fontsize=12, fontweight="bold")
        ax.legend(title="Horizon (weeks)", title_fontsize=11, fontsize=10, loc="best")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

    plt.tight_layout()
    output_path = output_dir / "metrics_comparison_all.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()


def plot_horizon_degradation(df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Metric degradation with longer horizons", fontsize=16, fontweight="bold", y=1.02)

    ax1 = axes[0]
    ax2 = axes[1]
    for model in df["model"].unique():
        model_data = df[df["model"] == model].sort_values("horizon")
        ax1.plot(model_data["horizon"], model_data["MAE"], marker="o", linewidth=2.5, markersize=8, label=model)
        ax2.plot(model_data["horizon"], model_data["WAPE"], marker="s", linewidth=2.5, markersize=8, label=model)

    ax1.set_title("MAE vs forecast horizon", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Horizon (weeks)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("MAE", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=10, loc="best", framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle="--")

    ax2.set_title("WAPE vs forecast horizon", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Horizon (weeks)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("WAPE", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10, loc="best", framealpha=0.9)
    ax2.grid(True, alpha=0.3, linestyle="--")

    plt.tight_layout()
    output_path = output_dir / "horizon_degradation.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()


def plot_model_ranking(df: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 8))
    avg_mae = df.groupby("model")["MAE"].mean().sort_values()
    colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, len(avg_mae)))
    bars = ax.barh(avg_mae.index, avg_mae.values, color=colors, edgecolor="black", linewidth=1.5)

    ax.set_title("Model ranking by average MAE", fontsize=16, fontweight="bold", pad=20)
    ax.set_xlabel("Average MAE (all horizons)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Model", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x", linestyle="--")

    for bar, value in zip(bars, avg_mae.values):
        ax.text(value + 0.02, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=11)

    plt.tight_layout()
    output_path = output_dir / "model_ranking.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()


def plot_heatmap(df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle("Metric heatmaps", fontsize=18, fontweight="bold", y=0.995)

    metrics = ["MAE", "RMSE", "sMAPE", "WAPE"]
    for idx, metric in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        pivot = df.pivot(index="model", columns="horizon", values=metric)
        im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")

        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticklabels(pivot.index)

        for row_idx in range(len(pivot.index)):
            for col_idx in range(len(pivot.columns)):
                ax.text(col_idx, row_idx, f"{pivot.values[row_idx, col_idx]:.3f}", ha="center", va="center", fontsize=10)

        ax.set_title(f"{metric} heatmap", fontsize=14, fontweight="bold", pad=10)
        ax.set_xlabel("Horizon (weeks)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Model", fontsize=12, fontweight="bold")
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(metric, fontsize=11)

    plt.tight_layout()
    output_path = output_dir / "metrics_heatmap.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()


def plot_best_model_per_horizon(df: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    best_models = df.loc[df.groupby("horizon")["MAE"].idxmin()]

    x = best_models["horizon"].values
    y = best_models["MAE"].values
    labels = best_models["model"].values
    colors = plt.cm.Set3(np.linspace(0, 1, len(x)))
    bars = ax.bar(x, y, color=colors, edgecolor="black", linewidth=2, width=0.6)

    ax.set_title("Best model per horizon", fontsize=16, fontweight="bold", pad=20)
    ax.set_xlabel("Forecast horizon (weeks)", fontsize=13, fontweight="bold")
    ax.set_ylabel("MAE", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.grid(True, alpha=0.3, axis="y", linestyle="--")

    for bar, label, value in zip(bars, labels, y):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.05,
            f"{label}\n{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    output_path = output_dir / "best_model_per_horizon.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()


def plot_segment_performance(
    segment_metrics: pd.DataFrame,
    model_name: str,
    segment_name: str,
    metric: str,
    output_path: Path,
    max_segments: int = 10,
) -> None:
    filtered = segment_metrics[
        (segment_metrics["model"] == model_name)
        & (segment_metrics["segment"] == segment_name)
        & segment_metrics["actual_sum"].fillna(0).ge(50)
        & segment_metrics["n_obs"].fillna(0).ge(20)
        & np.isfinite(segment_metrics[metric])
    ].copy()
    if filtered.empty:
        return

    filtered = filtered.sort_values(metric, ascending=False).head(max_segments).sort_values(metric, ascending=True)

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(filtered["segment_value"], filtered[metric], color="#ff7f0e", edgecolor="black")
    ax.set_title(f"{model_name}: {metric} by {segment_name}", fontsize=15, fontweight="bold")
    ax.set_xlabel(metric, fontsize=12, fontweight="bold")
    ax.set_ylabel(segment_name, fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3, linestyle="--")

    for bar, value in zip(bars, filtered[metric]):
        ax.text(value + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()


def plot_feature_importance(feature_importance: pd.DataFrame, output_path: Path, top_n: int = 15) -> None:
    filtered = feature_importance.sort_values("importance", ascending=False).head(top_n).sort_values("importance")
    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(filtered["feature"], filtered["importance"], color="#2ca02c", edgecolor="black")

    ax.set_title("Top feature importances (CatBoost, horizon 4)", fontsize=15, fontweight="bold")
    ax.set_xlabel("Importance", fontsize=12, fontweight="bold")
    ax.set_ylabel("Feature", fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3, linestyle="--")

    for bar, value in zip(bars, filtered["importance"]):
        ax.text(value + 0.02, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()


def print_summary(df: pd.DataFrame, segment_metrics: pd.DataFrame | None, leakage_report: pd.DataFrame | None) -> None:
    print("\n" + "=" * 80)
    print("FORECASTING SUMMARY".center(80))
    print("=" * 80)

    best = df.loc[df.groupby("horizon")["MAE"].idxmin()]
    for _, row in best.iterrows():
        print(
            f"H{int(row['horizon'])}: {row['model']:<22} "
            f"MAE={row['MAE']:.3f} RMSE={row['RMSE']:.3f} WAPE={row['WAPE']:.3f}"
        )

    if leakage_report is not None:
        passed = int(leakage_report["passed"].sum())
        total = int(len(leakage_report))
        print(f"\nLeakage checks passed: {passed}/{total}")

    if segment_metrics is not None and not segment_metrics.empty:
        catboost_scenarios = segment_metrics[
            (segment_metrics["model"] == "CatBoost_Tweedie")
            & (segment_metrics["segment"] == "scenario_type")
            & segment_metrics["actual_sum"].fillna(0).ge(50)
            & np.isfinite(segment_metrics["WAPE"])
        ].sort_values("WAPE", ascending=False)
        if not catboost_scenarios.empty:
            worst = catboost_scenarios.iloc[0]
            print(
                f"Worst scenario for CatBoost by WAPE: {worst['segment_value']} "
                f"(WAPE={worst['WAPE']:.3f}, n={int(worst['n_obs'])})"
            )

    print("=" * 80 + "\n")


def main() -> None:
    try:
        metrics_dir = Path("results/metrics")
        diagnostics_dir = Path("results/diagnostics")
        output_dir = Path("reports/figures")
        output_dir.mkdir(parents=True, exist_ok=True)

        horizons = [1, 2, 4, 8]
        metrics = load_all_metrics(metrics_dir, horizons)
        if metrics is None:
            raise FileNotFoundError("No metrics files found")

        plot_metrics_comparison(metrics, output_dir)
        plot_horizon_degradation(metrics, output_dir)
        plot_model_ranking(metrics, output_dir)
        plot_heatmap(metrics, output_dir)
        plot_best_model_per_horizon(metrics, output_dir)

        segment_path = diagnostics_dir / "segment_metrics_h4.csv"
        feature_path = diagnostics_dir / "feature_importance_h4.csv"
        leakage_path = diagnostics_dir / "leakage_report.csv"

        segment_metrics = pd.read_csv(segment_path) if segment_path.exists() else None
        feature_importance = pd.read_csv(feature_path) if feature_path.exists() else None
        leakage_report = pd.read_csv(leakage_path) if leakage_path.exists() else None

        if segment_metrics is not None:
            best_model_h4 = (
                pd.read_csv(metrics_dir / "metrics_h4_overall.csv").sort_values(["MAE", "RMSE"]).iloc[0]["model"]
            )
            plot_segment_performance(
                segment_metrics,
                best_model_h4,
                "Product Category",
                "WAPE",
                output_dir / "category_wape_h4.png",
                max_segments=7,
            )
            plot_segment_performance(
                segment_metrics,
                best_model_h4,
                "scenario_type",
                "WAPE",
                output_dir / "scenario_wape_h4.png",
                max_segments=8,
            )

        if feature_importance is not None:
            plot_feature_importance(feature_importance, output_dir / "feature_importance_h4.png")

        print_summary(metrics, segment_metrics, leakage_report)
        sys.exit(0)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
