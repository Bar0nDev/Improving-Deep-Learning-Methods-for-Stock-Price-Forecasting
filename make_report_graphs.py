"""Create clean, presentation-ready figures from the completed Video 2 results."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_ORDER = ["GRU", "LSTM", "CNN_LSTM", "LSTM_CNN"]
MODEL_LABELS = {
    "GRU": "GRU",
    "LSTM": "LSTM",
    "CNN_LSTM": "CNN-LSTM",
    "LSTM_CNN": "LSTM-CNN",
}
MODEL_COLORS = {
    "GRU": "#2a9d8f",
    "LSTM": "#457b9d",
    "CNN_LSTM": "#e76f51",
    "LSTM_CNN": "#8e6bbd",
}
STOCK_ORDER = ["AAPL", "AMZN", "MSFT", "NVDA", "TSLA"]
FEATURE_LABELS = {
    "ohlcv": "OHLCV",
    "return": "Return",
    "sma5": "SMA-5",
    "sma20": "SMA-20",
    "rsi14": "RSI-14",
    "volatility10": "Volatility-10",
    "technical": "All technical",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "report_graphs",
    )
    parser.add_argument(
        "--standard-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "multi_stock_tech5",
        help="Completed standard multi-stock walk-forward results.",
    )
    parser.add_argument(
        "--loso-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "loso_tech5_100ep",
        help="Completed 100-epoch early-stopping LOSO results.",
    )
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "ablation_comparison",
    )
    parser.add_argument(
        "--kernel-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "kernel_comparison",
    )
    parser.add_argument(
        "--example-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "video2_ohlcv",
        help="AAPL baseline results used for a representative forecast plot.",
    )
    return parser.parse_args()


def configure_plotting() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 240,
            "axes.titleweight": "bold",
            "axes.titlesize": 16,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
        }
    )


def save_figure(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def model_label(value: str) -> str:
    return MODEL_LABELS.get(value, value)


def grouped_bars(
    frame: pd.DataFrame,
    category_column: str,
    value_column: str,
    category_order: list[str],
    model_column: str = "model",
    model_order: list[str] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots()
    model_order = model_order or MODEL_ORDER
    models = [model for model in model_order if model in frame[model_column].unique()]
    categories = [category for category in category_order if category in frame[category_column].unique()]
    pivot = frame.pivot(index=category_column, columns=model_column, values=value_column)
    pivot = pivot.reindex(index=categories, columns=models)
    x = np.arange(len(categories))
    width = 0.82 / max(1, len(models))
    for index, model in enumerate(models):
        offset = (index - (len(models) - 1) / 2) * width
        values = pivot[model].to_numpy(dtype=float)
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=model_label(model),
            color=MODEL_COLORS.get(model, "#777777"),
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2, rotation=90)
    ax.set_xticks(x, categories)
    ax.axhline(0, color="#333333", linewidth=1)
    return ax


def plot_multistock(standard_dir: Path, output_dir: Path) -> pd.DataFrame:
    path = standard_dir / "multi_stock_overall_model_comparison.csv"
    overall = pd.read_csv(path)

    figure, ax = plt.subplots(figsize=(13, 7))
    grouped_bars(overall, "stock", "R2", STOCK_ORDER, ax=ax)
    ax.set_title("Cross-stock model comparison")
    ax.set_xlabel("Stock")
    ax.set_ylabel("Average R² across t+1 to t+5")
    ax.legend(title="Model", loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.text(
        0.01,
        -0.18,
        "OHLCV • 30-day input • 5-day forecast • 5 walk-forward folds • max 20 epochs, patience 4",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    save_figure(figure, output_dir / "01_multistock_r2_by_stock.png")

    heatmap = overall.pivot(index="stock", columns="model", values="R2")
    heatmap = heatmap.reindex(index=STOCK_ORDER, columns=MODEL_ORDER)
    heatmap.columns = [model_label(column) for column in heatmap.columns]
    figure, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        linewidths=0.5,
        cbar_kws={"label": "Average R²"},
        ax=ax,
    )
    ax.set_title("Cross-stock R² heatmap")
    ax.set_xlabel("Model")
    ax.set_ylabel("Stock")
    save_figure(figure, output_dir / "02_multistock_r2_heatmap.png")

    return overall


def plot_loso(loso_dir: Path, output_dir: Path) -> pd.DataFrame:
    path = loso_dir / "loso_overall_by_stock_model.csv"
    overall = pd.read_csv(path)

    heatmap = overall.pivot(index="held_out_stock", columns="model", values="R2")
    heatmap = heatmap.reindex(index=STOCK_ORDER, columns=MODEL_ORDER)
    heatmap.columns = [model_label(column) for column in heatmap.columns]
    figure, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        linewidths=0.5,
        cbar_kws={"label": "Average R²"},
        ax=ax,
    )
    ax.set_title("Leave-one-stock-out generalization")
    ax.set_xlabel("Model")
    ax.set_ylabel("Held-out stock")
    ax.text(
        0.01,
        -0.16,
        "Each stock is excluded from training and used only as the final test set • max 100 epochs, patience 10",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    save_figure(figure, output_dir / "03_loso_r2_heatmap.png")

    summary = pd.read_csv(loso_dir / "loso_model_summary.csv")
    summary["model"] = pd.Categorical(summary["model"], categories=MODEL_ORDER, ordered=True)
    summary = summary.sort_values("model")
    figure, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].bar(
        [model_label(model) for model in summary["model"].astype(str)],
        summary["R2"],
        color=[MODEL_COLORS.get(str(model), "#777777") for model in summary["model"]],
    )
    axes[0].set_title("LOSO average R²")
    axes[0].set_ylabel("Average R² across held-out stocks and horizons")
    axes[0].axhline(0, color="#333333", linewidth=1)
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].bar_label(axes[0].containers[0], fmt="%.2f", padding=3)

    axes[1].bar(
        [model_label(model) for model in summary["model"].astype(str)],
        summary["MAPE"],
        color=[MODEL_COLORS.get(str(model), "#777777") for model in summary["model"]],
    )
    axes[1].set_title("LOSO average MAPE")
    axes[1].set_ylabel("MAPE (%) — lower is better")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].bar_label(axes[1].containers[0], fmt="%.1f", padding=3)
    figure.suptitle("Model performance on unseen stocks", y=1.03, fontsize=17, fontweight="bold")
    save_figure(figure, output_dir / "04_loso_model_summary.png")

    return overall


def plot_ablation(ablation_dir: Path, output_dir: Path) -> pd.DataFrame:
    overall = pd.read_csv(ablation_dir / "overall_model_comparison.csv")
    overall = overall[overall["model"] == "GRU"].copy()
    overall["feature_label"] = overall["feature_set"].map(FEATURE_LABELS).fillna(overall["feature_set"])
    overall = overall.sort_values("R2", ascending=True)

    figure, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].barh(overall["feature_label"], overall["R2"], color="#2a9d8f")
    axes[0].set_title("R²")
    axes[0].set_xlabel("Average R² across horizons and folds")
    axes[0].axvline(0, color="#333333", linewidth=1)
    axes[0].bar_label(axes[0].containers[0], fmt="%.2f", padding=3)

    axes[1].barh(overall["feature_label"], overall["RMSE"], color="#f4a261")
    axes[1].set_title("RMSE")
    axes[1].set_xlabel("Average RMSE — lower is better")
    axes[1].bar_label(axes[1].containers[0], fmt="%.2f", padding=3)
    figure.suptitle("GRU feature ablation on AAPL", y=1.03, fontsize=17, fontweight="bold")
    figure.text(
        0.5,
        -0.01,
        "Each run adds one feature set to the OHLCV inputs; 30-day input, 5-day forecast, max 20 epochs, patience 4",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    save_figure(figure, output_dir / "05_gru_feature_ablation.png")
    return overall


def plot_kernel(kernel_dir: Path, output_dir: Path) -> pd.DataFrame:
    overall = pd.read_csv(kernel_dir / "overall_model_comparison.csv")
    cnn = overall[overall["model"] == "CNN_LSTM"].copy()
    cnn["kernel_size"] = cnn["label"].str.extract(r"k=(\d+)")[0].astype(int)
    cnn = cnn.sort_values("kernel_size")

    figure, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].plot(cnn["kernel_size"], cnn["R2"], marker="o", linewidth=3, color="#e76f51")
    axes[0].axhline(0, color="#333333", linewidth=1)
    axes[0].set_title("R²")
    axes[0].set_xlabel("CNN kernel size")
    axes[0].set_ylabel("Average R² across horizons and folds")
    axes[0].set_xticks(cnn["kernel_size"])
    for _, row in cnn.iterrows():
        axes[0].annotate(f"{row['R2']:.2f}", (row["kernel_size"], row["R2"]), xytext=(0, 9), textcoords="offset points", ha="center")

    axes[1].plot(cnn["kernel_size"], cnn["RMSE"], marker="o", linewidth=3, color="#f4a261")
    axes[1].set_title("RMSE")
    axes[1].set_xlabel("CNN kernel size")
    axes[1].set_ylabel("Average RMSE — lower is better")
    axes[1].set_xticks(cnn["kernel_size"])
    for _, row in cnn.iterrows():
        axes[1].annotate(f"{row['RMSE']:.1f}", (row["kernel_size"], row["RMSE"]), xytext=(0, 9), textcoords="offset points", ha="center")
    figure.suptitle("CNN-LSTM kernel-size experiment", y=1.03, fontsize=17, fontweight="bold")
    figure.text(
        0.5,
        -0.01,
        "AAPL • OHLCV • 30-day input • 5-day forecast • max 20 epochs, patience 4",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    save_figure(figure, output_dir / "06_cnn_lstm_kernel_size.png")
    return cnn


def plot_horizons(standard_dir: Path, output_dir: Path) -> pd.DataFrame:
    frame = pd.read_csv(standard_dir / "multi_stock_mean_metrics_by_horizon.csv")
    frame = frame.groupby(["model", "horizon"], as_index=False)[["R2", "RMSE", "MAE", "MAPE"]].mean()
    frame["horizon_number"] = frame["horizon"].str.extract(r"(\d+)").astype(int)
    frame = frame.sort_values("horizon_number")

    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for model in MODEL_ORDER:
        subset = frame[frame["model"] == model]
        if subset.empty:
            continue
        axes[0].plot(
            subset["horizon_number"],
            subset["R2"],
            marker="o",
            linewidth=2.5,
            label=model_label(model),
            color=MODEL_COLORS.get(model, "#777777"),
        )
        axes[1].plot(
            subset["horizon_number"],
            subset["RMSE"],
            marker="o",
            linewidth=2.5,
            label=model_label(model),
            color=MODEL_COLORS.get(model, "#777777"),
        )
    axes[0].axhline(0, color="#333333", linewidth=1)
    axes[0].set_title("R² by forecast horizon")
    axes[0].set_xlabel("Days ahead")
    axes[0].set_ylabel("Average R² across stocks")
    axes[1].set_title("RMSE by forecast horizon")
    axes[1].set_xlabel("Days ahead")
    axes[1].set_ylabel("Average RMSE across stocks")
    for ax in axes:
        ax.set_xticks(range(1, 6))
        ax.legend(loc="best")
    figure.suptitle("Forecast performance as the horizon increases", y=1.03, fontsize=17, fontweight="bold")
    save_figure(figure, output_dir / "07_performance_by_horizon.png")
    return frame


def plot_example_forecast(example_dir: Path, output_dir: Path) -> None:
    path = example_dir / "predictions.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path, parse_dates=["prediction_origin"])
    frame = frame[frame["model"] == "GRU"].copy().sort_values(["fold", "prediction_origin"])
    if frame.empty:
        return

    horizon = 1
    figure, ax = plt.subplots(figsize=(14, 6))
    for fold, fold_frame in frame.groupby("fold", sort=True):
        ax.plot(
            fold_frame["prediction_origin"],
            fold_frame[f"actual_t+{horizon}"],
            color="#333333",
            linewidth=1.5,
            alpha=0.75,
            label="Actual" if fold == frame["fold"].min() else None,
        )
        ax.plot(
            fold_frame["prediction_origin"],
            fold_frame[f"predicted_t+{horizon}"],
            color="#2a9d8f",
            linewidth=1.5,
            alpha=0.85,
            label="GRU prediction" if fold == frame["fold"].min() else None,
        )
        if fold != frame["fold"].max():
            ax.axvline(fold_frame["prediction_origin"].max(), color="#999999", linestyle=":", linewidth=1)
    ax.set_title("Representative GRU forecast on AAPL")
    ax.set_xlabel("Prediction-origin date")
    ax.set_ylabel("Target price at t+1")
    ax.legend()
    ax.text(
        0.01,
        -0.18,
        "Lines are separated by walk-forward fold; each point predicts the next trading-day target from the preceding input window.",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    save_figure(figure, output_dir / "08_gru_example_forecast.png")


def main() -> None:
    args = parse_args()
    required = [
        args.standard_dir / "multi_stock_overall_model_comparison.csv",
        args.loso_dir / "loso_overall_by_stock_model.csv",
        args.ablation_dir / "overall_model_comparison.csv",
        args.kernel_dir / "overall_model_comparison.csv",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing completed result files:\n" + "\n".join(map(str, missing)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_plotting()
    standard = plot_multistock(args.standard_dir, args.output_dir)
    loso = plot_loso(args.loso_dir, args.output_dir)
    ablation = plot_ablation(args.ablation_dir, args.output_dir)
    kernel = plot_kernel(args.kernel_dir, args.output_dir)
    horizons = plot_horizons(args.standard_dir, args.output_dir)
    plot_example_forecast(args.example_dir, args.output_dir)

    # A compact data file makes it easy to quote the exact values in the slides.
    standard_summary = (
        standard.groupby("model", as_index=False)[["MAE", "RMSE", "MAPE", "R2"]]
        .mean()
        .assign(experiment="multi-stock walk-forward")
    )
    loso_summary = pd.read_csv(args.loso_dir / "loso_model_summary.csv").assign(
        experiment="leave-one-stock-out"
    )
    summary = pd.concat([standard_summary, loso_summary], ignore_index=True)
    summary.to_csv(args.output_dir / "report_metric_summary.csv", index=False)
    print(f"Saved report graphs to: {args.output_dir}")
    for path in sorted(args.output_dir.glob("*.png")):
        print(path.name)


if __name__ == "__main__":
    main()
