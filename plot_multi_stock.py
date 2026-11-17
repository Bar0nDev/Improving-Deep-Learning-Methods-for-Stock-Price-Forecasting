"""Plot model performance across stocks from a multi-stock experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_LABELS = {"CNN_LSTM": "CNN-LSTM", "LSTM_CNN": "LSTM-CNN"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "multi_stock",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mean_path = args.results_dir / "multi_stock_mean_metrics_by_horizon.csv"
    if not mean_path.exists():
        raise FileNotFoundError(f"Missing multi-stock results: {mean_path}")

    mean_metrics = pd.read_csv(mean_path)
    overall = (
        mean_metrics.groupby(["stock", "model"], as_index=False)[
            ["MAE", "RMSE", "MAPE", "R2"]
        ]
        .mean()
    )
    overall["model_label"] = overall["model"].map(MODEL_LABELS).fillna(overall["model"])
    plots_dir = args.results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=overall,
        x="stock",
        y="R2",
        hue="model_label",
        style="model_label",
        s=150,
    )
    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.title("Average R² by Stock and Model")
    plt.xlabel("Stock")
    plt.ylabel("Average R² across forecast horizons")
    plt.tight_layout()
    plt.savefig(plots_dir / "r2_scatter_by_stock_model.png", dpi=220, bbox_inches="tight")
    plt.close()

    r2_pivot = overall.pivot(index="stock", columns="model_label", values="R2")
    plt.figure(figsize=(9, max(3.5, len(r2_pivot) * 0.65)))
    sns.heatmap(
        r2_pivot,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        center=0,
        cbar_kws={"label": "Average R²"},
    )
    plt.title("Average R² by Stock and Model")
    plt.xlabel("Model")
    plt.ylabel("Stock")
    plt.tight_layout()
    plt.savefig(plots_dir / "r2_heatmap_by_stock_model.png", dpi=220, bbox_inches="tight")
    plt.close()

    print(overall.to_string(index=False))
    print(f"Saved multi-stock plots to: {plots_dir}")


if __name__ == "__main__":
    main()
