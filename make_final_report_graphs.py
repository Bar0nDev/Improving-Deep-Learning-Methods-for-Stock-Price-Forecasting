"""Create final presentation figures from the completed 100-epoch experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from make_report_graphs import (
    MODEL_COLORS,
    MODEL_LABELS,
    MODEL_ORDER,
    STOCK_ORDER,
    configure_plotting,
    grouped_bars,
    save_figure,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "report_graphs_final",
    )
    parser.add_argument(
        "--ohlcv-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "multi_stock_ohlcv_100ep",
    )
    parser.add_argument(
        "--rsi-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "multi_stock_rsi14_100ep",
    )
    parser.add_argument(
        "--loso-ohlcv-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "loso_tech5_100ep",
    )
    parser.add_argument(
        "--loso-rsi-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "loso_rsi14_100ep",
    )
    return parser.parse_args()


def read_csv(folder: Path, filename: str) -> pd.DataFrame:
    path = folder / filename
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def model_order_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["model"] = pd.Categorical(frame["model"], categories=MODEL_ORDER, ordered=True)
    return frame.sort_values("model")


def plot_ohlcv_stock_comparison(ohlcv: pd.DataFrame, output_dir: Path) -> None:
    figure, ax = plt.subplots(figsize=(13, 7))
    grouped_bars(ohlcv, "stock", "R2", STOCK_ORDER, ax=ax)
    ax.set_title("Final OHLCV model comparison across stocks")
    ax.set_xlabel("Stock")
    ax.set_ylabel("Average R² across t+1 to t+5")
    ax.legend(title="Model", loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.text(
        0.01,
        -0.18,
        "30-day input • 5-day forecast • 5 walk-forward folds • maximum 100 epochs • patience 10",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    save_figure(figure, output_dir / "01_final_ohlcv_r2_by_stock.png")


def plot_heatmap(
    frame: pd.DataFrame,
    row_column: str,
    title: str,
    y_label: str,
    output_path: Path,
    footer: str,
) -> None:
    heatmap = frame.pivot(index=row_column, columns="model", values="R2")
    heatmap = heatmap.reindex(index=STOCK_ORDER, columns=MODEL_ORDER)
    heatmap.columns = [MODEL_LABELS[column] for column in heatmap.columns]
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
    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel(y_label)
    ax.text(0.01, -0.16, footer, transform=ax.transAxes, fontsize=10, color="#555555")
    save_figure(figure, output_path)


def plot_feature_comparison(ohlcv: pd.DataFrame, rsi: pd.DataFrame, output_dir: Path) -> None:
    ohlcv_summary = ohlcv.groupby("model", as_index=False)[["R2", "RMSE", "MAPE"]].mean()
    rsi_summary = rsi.groupby("model", as_index=False)[["R2", "RMSE", "MAPE"]].mean()
    combined = ohlcv_summary.merge(rsi_summary, on="model", suffixes=("_OHLCV", "_RSI14"))
    combined = model_order_frame(combined)

    x = np.arange(len(combined))
    width = 0.36
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for axis, metric, ylabel in (
        (axes[0], "R2", "Average R² across stocks"),
        (axes[1], "MAPE", "Average MAPE (%)"),
    ):
        bars_ohlcv = axis.bar(
            x - width / 2,
            combined[f"{metric}_OHLCV"],
            width,
            label="OHLCV",
            color="#457b9d",
        )
        bars_rsi = axis.bar(
            x + width / 2,
            combined[f"{metric}_RSI14"],
            width,
            label="OHLCV + RSI-14",
            color="#2a9d8f",
        )
        axis.bar_label(bars_ohlcv, fmt="%.2f" if metric == "R2" else "%.1f", fontsize=8, padding=2)
        axis.bar_label(bars_rsi, fmt="%.2f" if metric == "R2" else "%.1f", fontsize=8, padding=2)
        axis.set_title(metric)
        axis.set_ylabel(ylabel)
        axis.set_xticks(x, [MODEL_LABELS[str(model)] for model in combined["model"]], rotation=25)
        if metric == "R2":
            axis.axhline(0, color="#333333", linewidth=1)
        axis.legend()
    figure.suptitle("OHLCV versus RSI-14 using the same final training settings", y=1.03, fontsize=17, fontweight="bold")
    figure.text(
        0.5,
        -0.01,
        "Five stocks • 30-day input • 5-day forecast • maximum 100 epochs • patience 10",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    save_figure(figure, output_dir / "04_final_ohlcv_vs_rsi14.png")
    combined.to_csv(output_dir / "final_ohlcv_vs_rsi14_summary.csv", index=False)


def plot_loso_comparison(
    loso_ohlcv: pd.DataFrame,
    loso_rsi: pd.DataFrame,
    output_dir: Path,
) -> None:
    ohlcv_summary = loso_ohlcv.groupby("model", as_index=False)[["R2", "MAPE"]].mean()
    rsi_summary = loso_rsi.groupby("model", as_index=False)[["R2", "MAPE"]].mean()
    combined = ohlcv_summary.merge(rsi_summary, on="model", suffixes=("_OHLCV", "_RSI14"))
    combined = model_order_frame(combined)

    x = np.arange(len(combined))
    width = 0.36
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for axis, metric, ylabel in (
        (axes[0], "R2", "Average R² across held-out stocks"),
        (axes[1], "MAPE", "Average MAPE (%)"),
    ):
        bars_ohlcv = axis.bar(
            x - width / 2,
            combined[f"{metric}_OHLCV"],
            width,
            label="OHLCV",
            color="#457b9d",
        )
        bars_rsi = axis.bar(
            x + width / 2,
            combined[f"{metric}_RSI14"],
            width,
            label="OHLCV + RSI-14",
            color="#2a9d8f",
        )
        axis.bar_label(bars_ohlcv, fmt="%.2f" if metric == "R2" else "%.1f", fontsize=8, padding=2)
        axis.bar_label(bars_rsi, fmt="%.2f" if metric == "R2" else "%.1f", fontsize=8, padding=2)
        axis.set_title(metric)
        axis.set_ylabel(ylabel)
        axis.set_xticks(x, [MODEL_LABELS[str(model)] for model in combined["model"]], rotation=25)
        if metric == "R2":
            axis.axhline(0, color="#333333", linewidth=1)
        axis.legend()
    figure.suptitle("Leave-one-stock-out feature comparison", y=1.03, fontsize=17, fontweight="bold")
    figure.text(
        0.5,
        -0.01,
        "Each held-out stock was excluded from training; maximum 100 epochs and patience 10",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    save_figure(figure, output_dir / "05_final_loso_ohlcv_vs_rsi14.png")
    combined.to_csv(output_dir / "final_loso_ohlcv_vs_rsi14_summary.csv", index=False)


def plot_horizon(ohlcv_dir: Path, output_dir: Path) -> None:
    frame = read_csv(ohlcv_dir, "multi_stock_mean_metrics_by_horizon.csv")
    frame = frame.groupby(["model", "horizon"], as_index=False)[["R2", "RMSE"]].mean()
    frame["horizon_number"] = frame["horizon"].str.extract(r"(\d+)").astype(int)
    frame = frame.sort_values("horizon_number")

    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for model in MODEL_ORDER:
        subset = frame[frame["model"] == model]
        if subset.empty:
            continue
        color = MODEL_COLORS[model]
        axes[0].plot(subset["horizon_number"], subset["R2"], marker="o", linewidth=2.5, label=MODEL_LABELS[model], color=color)
        axes[1].plot(subset["horizon_number"], subset["RMSE"], marker="o", linewidth=2.5, label=MODEL_LABELS[model], color=color)
    axes[0].axhline(0, color="#333333", linewidth=1)
    axes[0].set_title("R² by forecast horizon")
    axes[0].set_xlabel("Days ahead")
    axes[0].set_ylabel("Average R² across stocks")
    axes[1].set_title("RMSE by forecast horizon")
    axes[1].set_xlabel("Days ahead")
    axes[1].set_ylabel("Average RMSE across stocks")
    for axis in axes:
        axis.set_xticks(range(1, 6))
        axis.legend()
    figure.suptitle("Final OHLCV performance by forecast horizon", y=1.03, fontsize=17, fontweight="bold")
    save_figure(figure, output_dir / "07_final_performance_by_horizon.png")


def plot_example_forecast(ohlcv_dir: Path, output_dir: Path) -> None:
    frame = read_csv(ohlcv_dir, "multi_stock_predictions.csv")
    frame["prediction_origin"] = pd.to_datetime(frame["prediction_origin"])
    frame = frame[(frame["stock"] == "AAPL") & (frame["model"] == "GRU")].sort_values(["fold", "prediction_origin"])
    if frame.empty:
        return

    figure, axis = plt.subplots(figsize=(14, 6))
    for fold, fold_frame in frame.groupby("fold", sort=True):
        axis.plot(
            fold_frame["prediction_origin"],
            fold_frame["actual_t+1"],
            color="#333333",
            linewidth=1.5,
            alpha=0.75,
            label="Actual" if fold == frame["fold"].min() else None,
        )
        axis.plot(
            fold_frame["prediction_origin"],
            fold_frame["predicted_t+1"],
            color="#2a9d8f",
            linewidth=1.5,
            alpha=0.85,
            label="GRU prediction" if fold == frame["fold"].min() else None,
        )
        if fold != frame["fold"].max():
            axis.axvline(fold_frame["prediction_origin"].max(), color="#999999", linestyle=":", linewidth=1)
    axis.set_title("Final GRU forecast on AAPL")
    axis.set_xlabel("Prediction-origin date")
    axis.set_ylabel("Target closing price at t+1")
    axis.legend()
    axis.text(
        0.01,
        -0.18,
        "Final OHLCV run • five walk-forward folds • each fold is evaluated only on future observations",
        transform=axis.transAxes,
        fontsize=10,
        color="#555555",
    )
    save_figure(figure, output_dir / "08_final_gru_example_forecast.png")


def main() -> None:
    args = parse_args()
    required = [
        args.ohlcv_dir / "multi_stock_overall_model_comparison.csv",
        args.rsi_dir / "multi_stock_overall_model_comparison.csv",
        args.loso_ohlcv_dir / "loso_overall_by_stock_model.csv",
        args.loso_rsi_dir / "loso_overall_by_stock_model.csv",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing final result files:\n" + "\n".join(map(str, missing)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_plotting()

    ohlcv = read_csv(args.ohlcv_dir, "multi_stock_overall_model_comparison.csv")
    rsi = read_csv(args.rsi_dir, "multi_stock_overall_model_comparison.csv")
    loso_ohlcv = read_csv(args.loso_ohlcv_dir, "loso_overall_by_stock_model.csv")
    loso_rsi = read_csv(args.loso_rsi_dir, "loso_overall_by_stock_model.csv")

    plot_ohlcv_stock_comparison(ohlcv, args.output_dir)
    plot_heatmap(
        ohlcv,
        "stock",
        "Final OHLCV R² heatmap",
        "Stock",
        args.output_dir / "02_final_ohlcv_heatmap.png",
        "Maximum 100 epochs • patience 10 • average across t+1 to t+5",
    )
    plot_heatmap(
        rsi,
        "stock",
        "Final OHLCV plus RSI-14 R² heatmap",
        "Stock",
        args.output_dir / "03_final_rsi14_heatmap.png",
        "Maximum 100 epochs • patience 10 • average across t+1 to t+5",
    )
    plot_feature_comparison(ohlcv, rsi, args.output_dir)
    plot_loso_comparison(loso_ohlcv, loso_rsi, args.output_dir)
    plot_heatmap(
        loso_ohlcv,
        "held_out_stock",
        "Final OHLCV leave-one-stock-out R²",
        "Held-out stock",
        args.output_dir / "06_final_loso_ohlcv_heatmap.png",
        "The held-out stock was excluded from training and scaler fitting",
    )
    plot_horizon(args.ohlcv_dir, args.output_dir)
    plot_example_forecast(args.ohlcv_dir, args.output_dir)

    standard_summary = ohlcv.groupby("model", as_index=False)[["MAE", "RMSE", "MAPE", "R2"]].mean()
    standard_summary.insert(0, "experiment", "multi-stock OHLCV")
    rsi_summary = rsi.groupby("model", as_index=False)[["MAE", "RMSE", "MAPE", "R2"]].mean()
    rsi_summary.insert(0, "experiment", "multi-stock OHLCV + RSI-14")
    loso_ohlcv_summary = loso_ohlcv.groupby("model", as_index=False)[["MAE", "RMSE", "MAPE", "R2"]].mean()
    loso_ohlcv_summary.insert(0, "experiment", "LOSO OHLCV")
    loso_rsi_summary = loso_rsi.groupby("model", as_index=False)[["MAE", "RMSE", "MAPE", "R2"]].mean()
    loso_rsi_summary.insert(0, "experiment", "LOSO OHLCV + RSI-14")
    pd.concat([standard_summary, rsi_summary, loso_ohlcv_summary, loso_rsi_summary], ignore_index=True).to_csv(
        args.output_dir / "final_metric_summary.csv", index=False
    )
    print(f"Saved final report graphs to: {args.output_dir}")
    for path in sorted(args.output_dir.glob("*.png")):
        print(path.name)


if __name__ == "__main__":
    main()
