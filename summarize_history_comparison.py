"""Combine results from multiple input-history experiments into one table."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--input-days",
        nargs="+",
        type=int,
        default=[30, 50, 60],
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames: list[pd.DataFrame] = []

    for input_days in args.input_days:
        result_dir = args.root / f"history_{input_days}_horizon_30"
        metrics_path = result_dir / "mean_metrics_by_model_horizon.csv"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing result file: {metrics_path}")
        frame = pd.read_csv(metrics_path)
        frame.insert(0, "input_days", input_days)
        frames.append(frame)

    comparison = pd.concat(frames, ignore_index=True)
    comparison["horizon_number"] = comparison["horizon"].str[2:].astype(int)
    comparison = comparison.sort_values(["input_days", "model", "horizon_number"])

    output_path = args.output or args.root / "history_comparison.csv"
    comparison.to_csv(output_path, index=False)
    print(comparison.to_string(index=False))
    print(f"\nSaved comparison to: {output_path}")

    summary = (
        comparison.groupby(["input_days", "model"])[["MAE", "RMSE", "MAPE", "R2"]]
        .mean()
        .reset_index()
    )
    print("\nAverage across all 30 forecast horizons:")
    print(summary.to_string(index=False))

    final_horizon = comparison[comparison["horizon_number"].eq(30)]
    print("\nPerformance at t+30:")
    print(final_horizon.to_string(index=False))


if __name__ == "__main__":
    main()

