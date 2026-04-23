"""Generate an HTML report with metrics, diagnostics and methodology notes."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd


def load_all_metrics(metrics_dir: Path, horizons: list[int]) -> pd.DataFrame | None:
    all_results = []
    for horizon in horizons:
        metrics_path = metrics_dir / f"metrics_h{horizon}_overall.csv"
        if metrics_path.exists():
            df = pd.read_csv(metrics_path)
            df["horizon"] = horizon
            all_results.append(df)
    return pd.concat(all_results, ignore_index=True) if all_results else None


def load_optional_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def format_table(df: pd.DataFrame, round_cols: dict[str, int] | None = None) -> str:
    if df is None or df.empty:
        return "<p class='muted'>No data available.</p>"

    table = df.copy()
    if round_cols:
        for column, digits in round_cols.items():
            if column in table.columns:
                table[column] = table[column].astype(float).round(digits)

    return table.to_html(index=False, border=0, classes="report-table")


def figure_card(src: str, caption: str) -> str:
    return f"""
        <div class="image-card">
            <img src="{html.escape(src)}" alt="{html.escape(caption)}">
            <div class="caption">{html.escape(caption)}</div>
        </div>
    """


def generate_html_report(
    metrics: pd.DataFrame,
    figures_dir: Path,
    output_path: Path,
    segment_extremes: pd.DataFrame | None,
    feature_importance: pd.DataFrame | None,
    leakage_report: pd.DataFrame | None,
) -> None:
    best_models = metrics.loc[metrics.groupby("horizon")["MAE"].idxmin()].sort_values("horizon")
    avg_metrics = metrics.groupby("model")[["MAE", "RMSE", "WAPE"]].mean().sort_values("MAE")
    best_model_name = str(avg_metrics.index[0])

    leakage_passed = int(leakage_report["passed"].sum()) if leakage_report is not None else 0
    leakage_total = int(len(leakage_report)) if leakage_report is not None else 0

    feature_preview = None
    if feature_importance is not None and not feature_importance.empty:
        feature_preview = feature_importance.head(10).copy()

    best_segments = None
    worst_segments = None
    if segment_extremes is not None and not segment_extremes.empty:
        best_segments = segment_extremes[segment_extremes["rank_group"] == "best"].copy()
        worst_segments = segment_extremes[segment_extremes["rank_group"] == "worst"].copy()

    figures_html = "".join(
        [
            figure_card("figures/metrics_comparison_all.png", "Overall metric comparison"),
            figure_card("figures/model_ranking.png", "Average MAE ranking"),
            figure_card("figures/horizon_degradation.png", "Horizon degradation"),
            figure_card("figures/best_model_per_horizon.png", "Best model by horizon"),
            figure_card("figures/feature_importance_h4.png", "Top feature importances, H4"),
            figure_card("figures/category_wape_h4.png", "Segment WAPE by category, H4"),
            figure_card("figures/scenario_wape_h4.png", "Scenario diagnostics, H4"),
            figure_card("figures/metrics_heatmap.png", "Metric heatmaps"),
        ]
    )

    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Demand Forecasting Report</title>
    <style>
        * {{
            box-sizing: border-box;
        }}
        body {{
            margin: 0;
            font-family: "Segoe UI", sans-serif;
            background: linear-gradient(180deg, #f4f8fb 0%, #ffffff 100%);
            color: #213547;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 32px 24px 48px;
        }}
        .hero {{
            background: linear-gradient(135deg, #0b5d7a 0%, #138086 60%, #f4b860 100%);
            color: white;
            padding: 36px;
            border-radius: 24px;
            box-shadow: 0 18px 48px rgba(11, 93, 122, 0.18);
        }}
        .hero h1 {{
            margin: 0 0 12px;
            font-size: 2.6rem;
        }}
        .hero p {{
            margin: 0;
            max-width: 920px;
            line-height: 1.6;
            font-size: 1.05rem;
        }}
        .section {{
            margin-top: 32px;
            background: white;
            border-radius: 20px;
            padding: 28px;
            box-shadow: 0 8px 24px rgba(33, 53, 71, 0.08);
        }}
        .section h2 {{
            margin-top: 0;
            font-size: 1.5rem;
            color: #0b5d7a;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 18px;
            margin-top: 20px;
        }}
        .stat-card {{
            background: #f7fbfc;
            border: 1px solid #d7e7ed;
            border-radius: 18px;
            padding: 20px;
        }}
        .stat-card h3 {{
            margin: 0 0 8px;
            font-size: 0.95rem;
            color: #5b7282;
        }}
        .stat-card .value {{
            font-size: 2rem;
            font-weight: 700;
            color: #0b5d7a;
        }}
        .callout {{
            margin-top: 20px;
            padding: 18px 20px;
            background: #eef8f2;
            border-left: 5px solid #2f855a;
            border-radius: 14px;
            line-height: 1.6;
        }}
        .warning {{
            background: #fff7ea;
            border-left-color: #dd6b20;
        }}
        .report-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 18px;
        }}
        .report-table th {{
            background: #0b5d7a;
            color: white;
            padding: 12px;
            text-align: left;
        }}
        .report-table td {{
            padding: 12px;
            border-bottom: 1px solid #e5edf2;
        }}
        .report-table tr:nth-child(even) {{
            background: #f9fbfc;
        }}
        .image-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .image-card {{
            border: 1px solid #d7e7ed;
            border-radius: 18px;
            overflow: hidden;
            background: #fbfdff;
        }}
        .image-card img {{
            width: 100%;
            display: block;
        }}
        .caption {{
            padding: 14px 16px;
            font-weight: 600;
            color: #35566a;
        }}
        ul {{
            margin: 0;
            padding-left: 20px;
            line-height: 1.7;
        }}
        .muted {{
            color: #677b88;
        }}
        .footer {{
            margin-top: 24px;
            color: #6b7f8c;
            text-align: center;
            font-size: 0.95rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        <section class="hero">
            <h1>Demand Forecasting Report</h1>
            <p>
                The pipeline was upgraded with leakage-safe feature checks, richer price and promotion covariates,
                availability proxies, hierarchy-aware aggregates and segment-level diagnostics.
                The strongest average model is <strong>{html.escape(best_model_name)}</strong>.
            </p>
        </section>

        <section class="section">
            <h2>Key Results</h2>
            <div class="stats-grid">
                <div class="stat-card">
                    <h3>Best average model</h3>
                    <div class="value">{html.escape(best_model_name)}</div>
                </div>
                <div class="stat-card">
                    <h3>Average MAE</h3>
                    <div class="value">{avg_metrics.iloc[0]["MAE"]:.3f}</div>
                </div>
                <div class="stat-card">
                    <h3>Average WAPE</h3>
                    <div class="value">{avg_metrics.iloc[0]["WAPE"]:.3f}</div>
                </div>
                <div class="stat-card">
                    <h3>Leakage checks passed</h3>
                    <div class="value">{leakage_passed}/{leakage_total}</div>
                </div>
            </div>
            <div class="callout">
                The revised setup no longer relies on a single overall score. It now exposes where the model fails:
                by category, promo intensity, sparsity, volatility, seasonal weeks and stockout-risk proxy.
            </div>
        </section>

        <section class="section">
            <h2>Methodology Changes Reflected In This Version</h2>
            <ul>
                <li>Added explicit leakage validation for lag, rolling and hierarchy-derived features.</li>
                <li>Introduced availability proxies: availability rate, zero-sales streak and stockout-risk signal.</li>
                <li>Expanded price and promotion attributes with lagged, rolling, volatility and ratio features.</li>
                <li>Added hierarchy-aware aggregates on category, region and global levels.</li>
                <li>Added scenario diagnostics for promo, sparse history, seasonal peaks, volatility and stockout-risk cases.</li>
            </ul>
            <div class="callout warning">
                Real SKU-store inventory is not available in the source data. Because of that, stockout handling here is a proxy,
                and hierarchy enhancement is limited to category, region and global demand aggregation.
            </div>
        </section>

        <section class="section">
            <h2>Best Models By Horizon</h2>
            {format_table(best_models[["horizon", "model", "MAE", "RMSE", "WAPE"]], {"MAE": 3, "RMSE": 3, "WAPE": 3})}
        </section>

        <section class="section">
            <h2>Average Model Ranking</h2>
            {format_table(avg_metrics.reset_index().rename(columns={"index": "model"}), {"MAE": 3, "RMSE": 3, "WAPE": 3})}
        </section>

        <section class="section">
            <h2>Best And Worst Segments For {html.escape(best_model_name)}</h2>
            <p class="muted">Segments with too little demand were filtered out to keep WAPE interpretable.</p>
            {format_table(best_segments[["segment", "segment_value", "n_obs", "actual_sum", "MAE", "RMSE", "WAPE"]] if best_segments is not None else None, {"actual_sum": 1, "MAE": 3, "RMSE": 3, "WAPE": 3})}
            {format_table(worst_segments[["segment", "segment_value", "n_obs", "actual_sum", "MAE", "RMSE", "WAPE"]] if worst_segments is not None else None, {"actual_sum": 1, "MAE": 3, "RMSE": 3, "WAPE": 3})}
        </section>

        <section class="section">
            <h2>Top Features, Horizon 4</h2>
            {format_table(feature_preview, {"importance": 3})}
        </section>

        <section class="section">
            <h2>Visual Diagnostics</h2>
            <div class="image-grid">
                {figures_html}
            </div>
        </section>

        <section class="section">
            <h2>Residual Risks And Publication Notes</h2>
            <ul>
                <li>Zero sales still do not equal zero demand; the current dataset only allows a proxy, not true stock availability.</li>
                <li>There is no store-level dimension, so the hierarchy is partial rather than full SKU-category-store modeling.</li>
                <li>Inference-time guards for unseen categories and impossible inputs are documented as follow-up work for production deployment.</li>
                <li>The repository is now organized around reproducible scripts and generated diagnostics, which makes it suitable for publication as a coursework/demo artifact.</li>
            </ul>
        </section>

        <div class="footer">
            Automatically generated report for the revised demand forecasting workflow.
        </div>
    </div>
</body>
</html>
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_content, encoding="utf-8")


def main() -> None:
    try:
        metrics_dir = Path("results/metrics")
        diagnostics_dir = Path("results/diagnostics")
        figures_dir = Path("reports/figures")
        output_path = Path("reports/forecast_report.html")

        horizons = [1, 2, 4, 8]
        metrics = load_all_metrics(metrics_dir, horizons)
        if metrics is None:
            raise FileNotFoundError("Metrics files not found")

        generate_html_report(
            metrics=metrics,
            figures_dir=figures_dir,
            output_path=output_path,
            segment_extremes=load_optional_csv(diagnostics_dir / "segment_extremes_h4.csv"),
            feature_importance=load_optional_csv(diagnostics_dir / "feature_importance_h4.csv"),
            leakage_report=load_optional_csv(diagnostics_dir / "leakage_report.csv"),
        )
        print(f"Saved: {output_path}")
        sys.exit(0)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
