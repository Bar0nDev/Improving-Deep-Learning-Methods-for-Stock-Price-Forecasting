"""Run the same forecasting experiment across compatible stock-price CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.forecasting import (
    ExperimentConfig,
    SUPPORTED_FEATURE_SETS,
    SUPPORTED_MODELS,
    load_price_data,
    run_experiment,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Directory containing stock-price CSV files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "multi_stock",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        default=["lstm", "gru", "cnn_lstm"],
    )
    parser.add_argument(
        "--feature-set",
        choices=SUPPORTED_FEATURE_SETS,
        default="ohlcv",
    )
    parser.add_argument("--input-days", type=int, default=30)
    parser.add_argument("--forecast-days", type=int, default=5)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--cnn-kernel-size", type=int, choices=(3, 5, 10), default=3)
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        input_days=args.input_days,
        forecast_days=args.forecast_days,
        n_folds=args.n_folds,
        epochs=args.epochs,
        early_stopping_patience=args.patience,
        feature_set=args.feature_set,
        cnn_kernel_size=args.cnn_kernel_size,
    )

    metrics_frames: list[pd.DataFrame] = []
    mean_frames: list[pd.DataFrame] = []
    prediction_frames: list[pd.DataFrame] = []
    skipped: list[tuple[str, str]] = []

    csv_paths = sorted(args.data_dir.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in {args.data_dir}")

    print(f"Scanning {len(csv_paths)} CSV files in {args.data_dir}")
    for csv_path in csv_paths:
        stock = csv_path.stem.upper()
        try:
            frame = load_price_data(csv_path)
        except (ValueError, KeyError) as error:
            skipped.append((stock, str(error)))
            continue

        print(f"\n===== {stock} =====")
        metrics, means, predictions = run_experiment(
            frame,
            args.models,
            config,
            verbose=args.verbose,
        )
        for result_frame in (metrics, means, predictions):
            result_frame.insert(0, "stock", stock)
        metrics_frames.append(metrics)
        mean_frames.append(means)
        prediction_frames.append(predictions)

    if not metrics_frames:
        raise ValueError("No compatible daily OHLCV price CSVs were found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.concat(metrics_frames, ignore_index=True)
    mean_metrics = pd.concat(mean_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics.to_csv(args.output_dir / "multi_stock_walk_forward_metrics.csv", index=False)
    mean_metrics.to_csv(args.output_dir / "multi_stock_mean_metrics_by_horizon.csv", index=False)
    predictions.to_csv(args.output_dir / "multi_stock_predictions.csv", index=False)

    overall = (
        mean_metrics.groupby(["stock", "model"], as_index=False)[
            ["MAE", "RMSE", "MAPE", "R2"]
        ]
        .mean()
        .sort_values(["model", "R2"], ascending=[True, False])
    )
    overall.to_csv(args.output_dir / "multi_stock_overall_model_comparison.csv", index=False)

    print("\nAverage performance across horizons:")
    print(overall.to_string(index=False))
    print(f"\nCompatible stocks: {sorted(metrics['stock'].unique())}")
    print(f"Saved multi-stock outputs to: {args.output_dir}")

    if skipped:
        print("\nSkipped incompatible CSV files:")
        for stock, reason in skipped:
            print(f"- {stock}: {reason}")


if __name__ == "__main__":
    main()
