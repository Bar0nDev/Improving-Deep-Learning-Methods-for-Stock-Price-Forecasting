"""Evaluate stock-level generalization with leave-one-stock-out validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import MinMaxScaler

from src.forecasting import (
    ExperimentConfig,
    SUPPORTED_FEATURE_SETS,
    SUPPORTED_MODELS,
    build_model,
    create_test_sequences,
    create_train_sequences,
    get_feature_columns,
    load_price_data,
    prepare_feature_frame,
    set_seed,
)


PROJECT_ROOT = Path(__file__).resolve().parent
TARGET = "Close"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "leave_one_stock_out",
    )
    parser.add_argument("--models", nargs="+", choices=SUPPORTED_MODELS, default=["lstm", "gru"])
    parser.add_argument("--feature-set", choices=SUPPORTED_FEATURE_SETS, default="ohlcv")
    parser.add_argument("--input-days", type=int, default=30)
    parser.add_argument("--forecast-days", type=int, default=5)
    parser.add_argument("--initial-train-fraction", type=float, default=0.60)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--cnn-kernel-size", type=int, choices=(3, 5, 10), default=3)
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=0)
    return parser.parse_args()


def _metric_row(
    stock: str,
    model_name: str,
    horizon: int,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float | int | str]:
    return {
        "held_out_stock": stock,
        "model": model_name.upper(),
        "horizon": f"t+{horizon}",
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAPE": mean_absolute_percentage_error(actual, predicted) * 100,
        "R2": r2_score(actual, predicted),
    }


def _load_compatible_stocks(data_dir: Path) -> tuple[dict[str, pd.DataFrame], list[str]]:
    frames: dict[str, pd.DataFrame] = {}
    skipped: list[str] = []
    for path in sorted(data_dir.glob("*.csv")):
        stock = path.stem.upper()
        try:
            frames[stock] = load_price_data(path)
        except (ValueError, KeyError):
            skipped.append(stock)
    if len(frames) < 2:
        raise ValueError("LOSO evaluation requires at least two compatible price CSVs")
    return frames, skipped


def main() -> None:
    args = parse_args()
    if not 0 < args.initial_train_fraction < 1:
        raise ValueError("--initial-train-fraction must be between 0 and 1")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1")

    config = ExperimentConfig(
        input_days=args.input_days,
        forecast_days=args.forecast_days,
        initial_train_fraction=args.initial_train_fraction,
        epochs=args.epochs,
        validation_fraction=args.validation_fraction,
        early_stopping_patience=args.patience,
        feature_set=args.feature_set,
        cnn_kernel_size=args.cnn_kernel_size,
    )
    raw_frames, skipped = _load_compatible_stocks(args.data_dir)
    frames = {
        stock: prepare_feature_frame(frame, config.feature_set)
        for stock, frame in raw_frames.items()
    }
    feature_columns = get_feature_columns(config.feature_set)
    metrics_rows: list[dict[str, float | int | str]] = []

    print(f"Compatible stocks: {sorted(frames)}")
    for held_out_stock, held_out_frame in frames.items():
        training_stocks = [stock for stock in frames if stock != held_out_stock]
        print(f"\n===== Hold out {held_out_stock}; train on {training_stocks} =====")

        feature_scaler = MinMaxScaler()
        target_scaler = MinMaxScaler()
        pooled_features = pd.concat(
            [frames[stock][list(feature_columns)] for stock in training_stocks],
            ignore_index=True,
        )
        pooled_target = pd.concat(
            [frames[stock][[TARGET]] for stock in training_stocks],
            ignore_index=True,
        )
        feature_scaler.fit(pooled_features)
        target_scaler.fit(pooled_target)

        x_train_parts: list[np.ndarray] = []
        y_train_parts: list[np.ndarray] = []
        x_validation_parts: list[np.ndarray] = []
        y_validation_parts: list[np.ndarray] = []
        for stock in training_stocks:
            source_frame = frames[stock]
            source_features = feature_scaler.transform(source_frame[list(feature_columns)])
            source_target = target_scaler.transform(source_frame[[TARGET]])
            x_source, y_source = create_train_sequences(
                source_features,
                source_target,
                config.input_days,
                config.forecast_days,
            )
            validation_start = max(
                1, int(len(x_source) * (1 - config.validation_fraction))
            )
            x_train_parts.append(x_source[:validation_start])
            y_train_parts.append(y_source[:validation_start])
            x_validation_parts.append(x_source[validation_start:])
            y_validation_parts.append(y_source[validation_start:])

        x_train = np.concatenate(x_train_parts)
        y_train = np.concatenate(y_train_parts)
        x_validation = np.concatenate(x_validation_parts)
        y_validation = np.concatenate(y_validation_parts)
        x_full = np.concatenate([x_train, x_validation])
        y_full = np.concatenate([y_train, y_validation])

        heldout_features = feature_scaler.transform(held_out_frame[list(feature_columns)])
        heldout_target = target_scaler.transform(held_out_frame[[TARGET]])
        test_start = int(len(held_out_frame) * args.initial_train_fraction)
        context_start = test_start - config.input_days
        context_features = heldout_features[context_start:]
        context_target = heldout_target[context_start:]
        test_length = len(held_out_frame) - test_start
        x_test, y_test = create_test_sequences(
            context_features,
            context_target,
            test_length,
            config.input_days,
            config.forecast_days,
        )
        actual = target_scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(y_test.shape)

        for model_name in args.models:
            tf.keras.backend.clear_session()
            set_seed(config.seed)
            model = build_model(
                model_name,
                config.input_days,
                len(feature_columns),
                config.forecast_days,
                config.learning_rate,
                config.cnn_kernel_size,
            )
            print(f"{held_out_stock} {model_name.upper()}: selecting training duration")
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=config.early_stopping_patience,
                restore_best_weights=False,
                mode="min",
            )
            history = model.fit(
                x_train,
                y_train,
                epochs=config.epochs,
                batch_size=config.batch_size,
                validation_data=(x_validation, y_validation),
                callbacks=[early_stopping],
                verbose=args.verbose,
                shuffle=False,
            )
            best_epoch = int(np.argmin(history.history["val_loss"])) + 1
            tf.keras.backend.clear_session()
            set_seed(config.seed)
            model = build_model(
                model_name,
                config.input_days,
                len(feature_columns),
                config.forecast_days,
                config.learning_rate,
                config.cnn_kernel_size,
            )
            model.fit(
                x_full,
                y_full,
                epochs=best_epoch,
                batch_size=config.batch_size,
                verbose=0,
                shuffle=False,
            )
            predicted_scaled = model.predict(x_test, verbose=0)
            predicted = target_scaler.inverse_transform(
                predicted_scaled.reshape(-1, 1)
            ).reshape(predicted_scaled.shape)
            for horizon_index in range(config.forecast_days):
                metrics_rows.append(
                    _metric_row(
                        held_out_stock,
                        model_name,
                        horizon_index + 1,
                        actual[:, horizon_index],
                        predicted[:, horizon_index],
                    )
                )

    metrics = pd.DataFrame(metrics_rows)
    overall_by_stock = (
        metrics.groupby(["held_out_stock", "model"], as_index=False)[
            ["MAE", "RMSE", "MAPE", "R2"]
        ]
        .mean()
    )
    model_summary = (
        overall_by_stock.groupby("model", as_index=False)[["MAE", "RMSE", "MAPE", "R2"]]
        .mean()
        .sort_values("R2", ascending=False)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_dir / "loso_metrics.csv", index=False)
    overall_by_stock.to_csv(args.output_dir / "loso_overall_by_stock_model.csv", index=False)
    model_summary.to_csv(args.output_dir / "loso_model_summary.csv", index=False)

    print("\nLOSO performance by held-out stock:")
    print(overall_by_stock.to_string(index=False))
    print("\nAverage LOSO performance by model:")
    print(model_summary.to_string(index=False))
    print(f"\nSaved LOSO outputs to: {args.output_dir}")
    if skipped:
        print(f"Skipped incompatible CSV files: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
