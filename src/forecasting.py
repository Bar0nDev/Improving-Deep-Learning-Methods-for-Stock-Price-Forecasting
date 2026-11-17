"""Shared data, model, and evaluation code for the stock forecasting experiments."""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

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


BASE_FEATURES = ("Open", "High", "Low", "Close", "Volume")
TECHNICAL_FEATURES = ("Return", "SMA_5", "SMA_20", "RSI_14", "Volatility_10")
FEATURE_SETS = {
    "ohlcv": BASE_FEATURES,
    "return": BASE_FEATURES + ("Return",),
    "sma5": BASE_FEATURES + ("SMA_5",),
    "sma20": BASE_FEATURES + ("SMA_20",),
    "rsi14": BASE_FEATURES + ("RSI_14",),
    "volatility10": BASE_FEATURES + ("Volatility_10",),
    "technical": BASE_FEATURES + TECHNICAL_FEATURES,
}
# Keep FEATURES as an alias for the original baseline code and public API.
FEATURES = BASE_FEATURES
TARGET = "Close"
SUPPORTED_MODELS = ("lstm", "gru", "cnn_lstm", "lstm_cnn")
SUPPORTED_FEATURE_SETS = tuple(FEATURE_SETS)


@dataclass(frozen=True)
class ExperimentConfig:
    """Parameters kept identical across model architectures."""

    input_days: int = 30
    forecast_days: int = 5
    n_folds: int = 5
    initial_train_fraction: float = 0.60
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    validation_fraction: float = 0.15
    early_stopping_patience: int = 10
    feature_set: str = "ohlcv"
    cnn_kernel_size: int = 3
    seed: int = 67


def set_seed(seed: int) -> None:
    """Set the seeds used by Python, NumPy, and TensorFlow."""

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_price_data(path: str | Path) -> pd.DataFrame:
    """Load and validate a historical OHLCV dataset."""

    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    frame = pd.read_csv(data_path)
    required_columns = {"Date", *BASE_FEATURES}
    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    frame = frame.copy()
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values("Date").reset_index(drop=True)
    frame[list(BASE_FEATURES)] = frame[list(BASE_FEATURES)].apply(pd.to_numeric)

    if frame[list(BASE_FEATURES)].isna().any().any():
        raise ValueError("Dataset contains missing values in the OHLCV columns")

    # Every indicator is trailing-only: it uses the current row and earlier
    # rows, so it does not introduce future information into a sequence.
    returns = frame[TARGET].pct_change()
    frame["Return"] = returns
    frame["SMA_5"] = frame[TARGET].rolling(5).mean()
    frame["SMA_20"] = frame[TARGET].rolling(20).mean()

    change = frame[TARGET].diff()
    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)
    average_gain = gains.rolling(14).mean()
    average_loss = losses.rolling(14).mean()
    rsi = pd.Series(np.nan, index=frame.index, dtype=float)
    valid = average_gain.notna() & average_loss.notna()
    nonzero_loss = valid & average_loss.gt(0)
    rsi.loc[nonzero_loss] = 100 - (
        100 / (1 + average_gain.loc[nonzero_loss] / average_loss.loc[nonzero_loss])
    )
    rsi.loc[valid & average_loss.eq(0) & average_gain.gt(0)] = 100
    rsi.loc[valid & average_loss.eq(0) & average_gain.eq(0)] = 50
    frame["RSI_14"] = rsi
    frame["Volatility_10"] = returns.rolling(10).std()

    return frame


def get_feature_columns(feature_set: str) -> tuple[str, ...]:
    """Return the columns used by a named experiment feature set."""

    normalized_name = feature_set.lower()
    try:
        return FEATURE_SETS[normalized_name]
    except KeyError as error:
        choices = ", ".join(SUPPORTED_FEATURE_SETS)
        raise ValueError(f"Unsupported feature set '{feature_set}'. Choose from {choices}.") from error


def prepare_feature_frame(frame: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Select a feature set and remove only indicator warm-up rows."""

    columns = get_feature_columns(feature_set)
    prepared = frame.copy()
    missing = set(columns).difference(prepared.columns)
    if missing:
        raise ValueError(f"Dataset is missing feature columns: {sorted(missing)}")

    prepared = prepared.dropna(subset=list(columns)).reset_index(drop=True)
    if prepared.empty:
        raise ValueError("No rows remain after preparing the requested feature set")
    return prepared


def create_train_sequences(
    features: np.ndarray,
    target: np.ndarray,
    input_days: int,
    forecast_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create supervised sequences using only rows inside a training fold."""

    feature_windows: list[np.ndarray] = []
    target_windows: list[np.ndarray] = []
    target = np.asarray(target).reshape(-1)

    max_start = len(features) - input_days - forecast_days + 1
    for start in range(max_start):
        input_end = start + input_days
        target_end = input_end + forecast_days
        feature_windows.append(features[start:input_end])
        target_windows.append(target[input_end:target_end])

    if not feature_windows:
        raise ValueError("Not enough training rows for the configured sequence lengths")

    return np.asarray(feature_windows), np.asarray(target_windows)


def create_test_sequences(
    context_features: np.ndarray,
    context_target: np.ndarray,
    test_length: int,
    input_days: int,
    forecast_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create rolling test sequences using train context plus the test fold."""

    feature_windows: list[np.ndarray] = []
    target_windows: list[np.ndarray] = []
    context_target = np.asarray(context_target).reshape(-1)
    number_of_predictions = test_length - forecast_days + 1

    for start in range(max(0, number_of_predictions)):
        input_end = start + input_days
        target_end = input_end + forecast_days
        feature_windows.append(context_features[start:input_end])
        target_windows.append(context_target[input_end:target_end])

    if not feature_windows:
        raise ValueError("Test fold is shorter than the forecast horizon")

    return np.asarray(feature_windows), np.asarray(target_windows)


def create_walk_forward_splits(
    n_rows: int,
    n_folds: int,
    initial_train_fraction: float,
) -> Iterable[tuple[int, int, int, int]]:
    """Yield expanding-train, forward-only test fold boundaries."""

    initial_train_end = int(n_rows * initial_train_fraction)
    remaining_rows = n_rows - initial_train_end
    fold_size = remaining_rows // n_folds

    if fold_size < 1:
        raise ValueError("Dataset is too short for the requested number of folds")

    for fold in range(n_folds):
        train_end = initial_train_end + fold * fold_size
        test_start = train_end
        test_end = n_rows if fold == n_folds - 1 else test_start + fold_size
        yield fold + 1, train_end, test_start, test_end


def build_model(
    model_name: str,
    input_days: int,
    n_features: int,
    forecast_days: int,
    learning_rate: float,
    cnn_kernel_size: int = 3,
) -> tf.keras.Model:
    """Build an architecture with the same output contract for each model."""

    normalized_name = model_name.lower()
    recurrent_layer = {"lstm": tf.keras.layers.LSTM, "gru": tf.keras.layers.GRU}.get(
        normalized_name
    )
    if normalized_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}.")

    if normalized_name == "cnn_lstm":
        layers = [
            tf.keras.layers.Input(shape=(input_days, n_features)),
            tf.keras.layers.Conv1D(
                filters=32,
                kernel_size=cnn_kernel_size,
                padding="causal",
                activation="relu",
            ),
            tf.keras.layers.LSTM(64),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(forecast_days),
        ]
    elif normalized_name == "lstm_cnn":
        layers = [
            tf.keras.layers.Input(shape=(input_days, n_features)),
            tf.keras.layers.LSTM(64, return_sequences=True),
            tf.keras.layers.Conv1D(
                filters=32,
                kernel_size=cnn_kernel_size,
                padding="causal",
                activation="relu",
            ),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(forecast_days),
        ]
    else:
        layers = [
            tf.keras.layers.Input(shape=(input_days, n_features)),
            recurrent_layer(64),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(forecast_days),
        ]

    model = tf.keras.Sequential(
        layers,
        name=f"{normalized_name}_forecaster",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
    )
    return model


def _calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    model_name: str,
    feature_set: str,
    cnn_kernel_size: int,
    fold: int,
    horizon: int,
) -> dict[str, float | int | str]:
    """Calculate the four metrics used in the project report."""

    return {
        "model": model_name.upper(),
        "feature_set": feature_set,
        "cnn_kernel_size": cnn_kernel_size,
        "fold": fold,
        "horizon": f"t+{horizon}",
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAPE": mean_absolute_percentage_error(actual, predicted) * 100,
        "R2": r2_score(actual, predicted),
    }


def run_experiment(
    frame: pd.DataFrame,
    model_names: Sequence[str],
    config: ExperimentConfig,
    verbose: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train each model and return fold metrics, horizon means, and predictions."""

    unknown_models = set(model_names).difference(SUPPORTED_MODELS)
    if unknown_models:
        raise ValueError(f"Unsupported models: {sorted(unknown_models)}")

    feature_set = config.feature_set.lower()
    feature_columns = get_feature_columns(feature_set)
    working_frame = prepare_feature_frame(frame, feature_set)

    all_metrics: list[dict[str, float | int | str]] = []
    all_predictions: list[dict[str, float | int | str | pd.Timestamp]] = []

    for model_name in model_names:
        model_label = model_name.upper()
        print(f"\n===== {model_label} =====")

        for fold, train_end, test_start, test_end in create_walk_forward_splits(
            len(working_frame), config.n_folds, config.initial_train_fraction
        ):
            train_frame = working_frame.iloc[:train_end].copy()
            test_frame = working_frame.iloc[test_start:test_end].copy()

            feature_scaler = MinMaxScaler()
            target_scaler = MinMaxScaler()
            feature_scaler.fit(train_frame[list(feature_columns)])
            target_scaler.fit(train_frame[[TARGET]])

            train_features = feature_scaler.transform(train_frame[list(feature_columns)])
            train_target = target_scaler.transform(train_frame[[TARGET]])
            x_train, y_train = create_train_sequences(
                train_features,
                train_target,
                config.input_days,
                config.forecast_days,
            )

            context_start = test_start - config.input_days
            context_frame = working_frame.iloc[context_start:test_end].copy()
            context_features = feature_scaler.transform(context_frame[list(feature_columns)])
            context_target = target_scaler.transform(context_frame[[TARGET]])
            x_test, y_test = create_test_sequences(
                context_features,
                context_target,
                len(test_frame),
                config.input_days,
                config.forecast_days,
            )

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

            if verbose > 1 and fold == 1:
                model.summary()

            print(
                f"{model_label} fold {fold}: "
                f"train={len(train_frame)} rows, test={len(test_frame)} rows"
            )
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=config.early_stopping_patience,
                restore_best_weights=False,
                mode="min",
            )
            selection_history = model.fit(
                x_train,
                y_train,
                epochs=config.epochs,
                batch_size=config.batch_size,
                validation_split=config.validation_fraction,
                callbacks=[early_stopping],
                verbose=verbose,
                shuffle=False,
            )

            # The validation tail is used only to select the training duration.
            # Retrain from scratch on the complete fold so those validation rows
            # are not discarded from the final model.
            best_epoch = int(np.argmin(selection_history.history["val_loss"])) + 1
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
                x_train,
                y_train,
                epochs=best_epoch,
                batch_size=config.batch_size,
                verbose=0,
                shuffle=False,
            )
            print(
                f"{model_label} fold {fold}: "
                f"selected {best_epoch}/{config.epochs} epochs from validation"
            )

            predicted_scaled = model.predict(x_test, verbose=0)
            actual = target_scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(y_test.shape)
            predicted = target_scaler.inverse_transform(
                predicted_scaled.reshape(-1, 1)
            ).reshape(predicted_scaled.shape)

            for horizon_index in range(config.forecast_days):
                horizon = horizon_index + 1
                all_metrics.append(
                    _calculate_metrics(
                        actual[:, horizon_index],
                        predicted[:, horizon_index],
                        model_name,
                        feature_set,
                        config.cnn_kernel_size,
                        fold,
                        horizon,
                    )
                )

            for sample_index in range(len(actual)):
                prediction_origin = context_frame["Date"].iloc[
                    sample_index + config.input_days - 1
                ]
                row: dict[str, float | int | str | pd.Timestamp] = {
                    "model": model_label,
                    "feature_set": feature_set,
                    "cnn_kernel_size": config.cnn_kernel_size,
                    "fold": fold,
                    "prediction_origin": prediction_origin,
                }
                for horizon_index in range(config.forecast_days):
                    horizon = horizon_index + 1
                    row[f"actual_t+{horizon}"] = actual[sample_index, horizon_index]
                    row[f"predicted_t+{horizon}"] = predicted[sample_index, horizon_index]
                all_predictions.append(row)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df["horizon"] = pd.Categorical(
        metrics_df["horizon"],
        categories=[f"t+{i}" for i in range(1, config.forecast_days + 1)],
        ordered=True,
    )
    mean_metrics_df = (
        metrics_df.groupby(["feature_set", "model", "horizon"], observed=True)[
            ["MAE", "RMSE", "MAPE", "R2"]
        ]
        .mean()
        .reset_index()
    )
    predictions_df = pd.DataFrame(all_predictions)
    return metrics_df, mean_metrics_df, predictions_df


def save_results(
    metrics_df: pd.DataFrame,
    mean_metrics_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Save experiment outputs in a stable, report-friendly format."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(output_path / "walk_forward_metrics.csv", index=False)
    mean_metrics_df.to_csv(output_path / "mean_metrics_by_model_horizon.csv", index=False)
    predictions_df.to_csv(output_path / "predictions.csv", index=False)

