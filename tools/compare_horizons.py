"""Compare model performance across different forecast horizons.

This tool aggregates metrics from multiple horizon runs and creates
a comparison table showing how model accuracy degrades with longer horizons.
"""

import sys
from pathlib import Path

import pandas as pd


def compare_horizons(metrics_dir: Path, horizons: list[int]) -> pd.DataFrame:
    """Load and compare metrics across horizons."""
    all_results = []
    
    for h in horizons:
        metrics_path = metrics_dir / f"metrics_h{h}_overall.csv"
        if not metrics_path.exists():
            print(f"Warning: {metrics_path} not found, skipping horizon {h}", file=sys.stderr)
            continue
        
        df = pd.read_csv(metrics_path)
        df["horizon"] = h
        all_results.append(df)
    
    if not all_results:
        raise FileNotFoundError("No metrics files found")
    
    combined = pd.concat(all_results, ignore_index=True)
    return combined


def main():
    try:
        metrics_dir = Path("results/metrics")
        horizons = [1, 2, 4, 8]
        
        comparison = compare_horizons(metrics_dir, horizons)
        
        # Pivot for easier comparison
        for metric in ["MAE", "RMSE", "WAPE"]:
            print(f"\n{metric} by Model and Horizon:")
            pivot = comparison.pivot(index="model", columns="horizon", values=metric)
            print(pivot.to_string())
            print()
        
        # Find best model per horizon
        print("\nBest Model by Horizon (lowest MAE):")
        best = comparison.loc[comparison.groupby("horizon")["MAE"].idxmin()]
        print(best[["horizon", "model", "MAE", "RMSE", "WAPE"]].to_string(index=False))
        
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
