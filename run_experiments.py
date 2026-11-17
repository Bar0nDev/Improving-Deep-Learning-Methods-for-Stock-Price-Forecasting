"""Run the common LSTM and GRU forecasting experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.forecasting import (
    ExperimentConfig,
    SUPPORTED_FEATURE_SETS,
    SUPPORTED_MODELS,
    load_price_data,
    run_experiment,
    save_results,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "AAPL.csv",
        help="Path to an OHLCV CSV file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Directory for metrics and predictions",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        default=["lstm", "gru"],
        help="Architectures to compare",
    )
    parser.add_argument(
        "--feature-set",
        choices=SUPPORTED_FEATURE_SETS,
        default="ohlcv",
        help="Input feature set: original OHLCV or OHLCV plus technical indicators",
    )
    parser.add_argument(
        "--cnn-kernel-size",
        type=int,
        choices=(3, 5, 10),
        default=3,
        help="Temporal kernel width used by CNN-LSTM and LSTM-CNN models",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of expanding walk-forward test folds",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Number of validation epochs without improvement before stopping",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.15,
        help="Time-ordered fraction of each training sequence set used for validation",
    )
    parser.add_argument(
        "--input-days",
        type=int,
        default=30,
        help="Number of historical trading days provided to the model",
    )
    parser.add_argument(
        "--forecast-days",
        type=int,
        default=5,
        help="Number of future closing prices to forecast",
    )
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_days < 1:
        raise ValueError("--input-days must be at least 1")
    if args.forecast_days < 1:
        raise ValueError("--forecast-days must be at least 1")
    if args.patience < 0:
        raise ValueError("--patience cannot be negative")
    if args.n_folds < 1:
        raise ValueError("--n-folds must be at least 1")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1")

    config = ExperimentConfig(
        input_days=args.input_days,
        n_folds=args.n_folds,
        epochs=args.epochs,
        forecast_days=args.forecast_days,
        validation_fraction=args.validation_fraction,
        early_stopping_patience=args.patience,
        feature_set=args.feature_set,
        cnn_kernel_size=args.cnn_kernel_size,
    )
    frame = load_price_data(args.data)

    print(f"Dataset: {args.data}")
    print(f"Rows: {len(frame)} | Date range: {frame['Date'].min().date()} to {frame['Date'].max().date()}")
    print(
        "Configuration: "
        f"input={config.input_days} days, horizon={config.forecast_days} days, "
        f"features={config.feature_set}, cnn_kernel={config.cnn_kernel_size}, "
        f"folds={config.n_folds}, max_epochs={config.epochs}, "
        f"early_stopping_patience={config.early_stopping_patience}"
    )

    metrics_df, mean_metrics_df, predictions_df = run_experiment(
        frame,
        args.models,
        config,
        verbose=args.verbose,
    )
    save_results(metrics_df, mean_metrics_df, predictions_df, args.output_dir)

    print("\nMean performance by model and horizon:")
    print(mean_metrics_df.to_string(index=False))
    print(f"\nSaved experiment outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()

