"""Plot leave-one-stock-out generalization results."""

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
        default=PROJECT_ROOT / "results" / "leave_one_stock_out",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = args.results_dir / "loso_overall_by_stock_model.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing LOSO results: {path}")

    overall = pd.read_csv(path)
    overall["model_label"] = overall["model"].map(MODEL_LABELS).fillna(overall["model"])
    plots_dir = args.results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=overall,
        x="held_out_stock",
        y="R2",
        hue="model_label",
        style="model_label",
        s=150,
    )
    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.title("Leave-One-Stock-Out Generalization")
    plt.xlabel("Held-out stock")
    plt.ylabel("Average R² across forecast horizons")
    plt.tight_layout()
    plt.savefig(plots_dir / "loso_r2_scatter.png", dpi=220, bbox_inches="tight")
    plt.close()

    heatmap = overall.pivot(index="held_out_stock", columns="model_label", values="R2")
    plt.figure(figsize=(9, max(3.5, len(heatmap) * 0.65)))
    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        center=0,
        cbar_kws={"label": "Average R²"},
    )
    plt.title("LOSO Average R² by Held-Out Stock and Model")
    plt.xlabel("Model")
    plt.ylabel("Held-out stock")
    plt.tight_layout()
    plt.savefig(plots_dir / "loso_r2_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close()

    print(overall.to_string(index=False))
    print(f"Saved LOSO plots to: {plots_dir}")


if __name__ == "__main__":
    main()
