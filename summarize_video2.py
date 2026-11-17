"""Combine Video 2 experiment folders into comparison tables and figures."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent
METRICS = ("MAE", "RMSE", "MAPE", "R2")
FEATURE_LABELS = {
    "ohlcv": "OHLCV",
    "return": "Return",
    "sma5": "SMA-5",
    "sma20": "SMA-20",
    "rsi14": "RSI-14",
    "volatility10": "Volatility-10",
    "technical": "All technical",
}
MODEL_LABELS = {"CNN_LSTM": "CNN-LSTM", "LSTM_CNN": "LSTM-CNN"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results_dirs",
        nargs="+",
        type=Path,
        help="Experiment folders containing mean_metrics_by_model_horizon.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "video2_comparison",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames: list[pd.DataFrame] = []

    for results_dir in args.results_dirs:
        metrics_path = results_dir / "mean_metrics_by_model_horizon.csv"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing experiment summary: {metrics_path}")

        frame = pd.read_csv(metrics_path)
        if "feature_set" not in frame.columns:
            frame["feature_set"] = "ohlcv"
        if "cnn_kernel_size" not in frame.columns:
            kernel_match = re.search(r"kernel(\d+)", results_dir.name)
            inferred_kernel = int(kernel_match.group(1)) if kernel_match else 3
            frame["cnn_kernel_size"] = inferred_kernel
        frame["experiment"] = results_dir.name
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    combined["model_label"] = combined["model"].map(MODEL_LABELS).fillna(combined["model"])
    combined["feature_label"] = combined["feature_set"].map(FEATURE_LABELS).fillna(
        combined["feature_set"]
    )
    combined["kernel_label"] = combined.apply(
        lambda row: (
            f" (k={int(row['cnn_kernel_size'])})"
            if row["model"] in {"CNN_LSTM", "LSTM_CNN"}
            else ""
        ),
        axis=1,
    )
    combined["label"] = (
        combined["model_label"]
        + " + "
        + combined["feature_label"]
        + combined["kernel_label"]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output_dir / "mean_metrics_by_model_horizon.csv", index=False)

    overall = (
        combined.groupby(["label", "model", "feature_set"], as_index=False)[list(METRICS)]
        .mean()
        .sort_values("R2", ascending=False)
    )
    overall.to_csv(args.output_dir / "overall_model_comparison.csv", index=False)

    sns.set_theme(style="whitegrid", context="notebook")
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=overall, x="label", y="R2", ax=axes[0], color="#4C78A8")
    sns.barplot(data=overall, x="label", y="RMSE", ax=axes[1], color="#F58518")
    axes[0].set_title("Average R² Across Horizons and Folds")
    axes[0].set_ylabel("R²")
    axes[1].set_title("Average RMSE Across Horizons and Folds")
    axes[1].set_ylabel("RMSE")
    for axis in axes:
        axis.set_xlabel("")
        axis.tick_params(axis="x", rotation=30)
    figure.tight_layout()
    figure.savefig(args.output_dir / "overall_model_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    horizon_plot = plt.figure(figsize=(10, 5.5))
    horizon_order = sorted(
        combined["horizon"].unique(), key=lambda value: int(value.split("+")[1])
    )
    sns.lineplot(
        data=combined,
        x="horizon",
        y="R2",
        hue="label",
        style="label",
        markers=True,
        dashes=False,
        hue_order=overall["label"].tolist(),
        sort=False,
    )
    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.title("Feature Ablation: R² by Forecast Horizon")
    plt.xlabel("Forecast horizon")
    plt.ylabel("R²")
    plt.xticks(horizon_order, rotation=45, ha="right")
    plt.tight_layout()
    horizon_plot.savefig(
        args.output_dir / "ablation_r2_by_horizon.png", dpi=220, bbox_inches="tight"
    )
    plt.close(horizon_plot)

    print(overall.to_string(index=False))
    print(f"Saved Video 2 comparison outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
