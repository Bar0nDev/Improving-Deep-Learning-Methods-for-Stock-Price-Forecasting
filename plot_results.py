"""Generate the comparison figures used in Progress Report Video 1."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent
def save_current_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def horizon_number(horizon: str) -> int:
    return int(horizon.split("+")[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Directory containing experiment CSV outputs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(results_dir / "walk_forward_metrics.csv")
    mean_metrics = pd.read_csv(results_dir / "mean_metrics_by_model_horizon.csv")
    predictions = pd.read_csv(results_dir / "predictions.csv", parse_dates=["prediction_origin"])
    price_data = pd.read_csv(PROJECT_ROOT / "data" / "AAPL.csv", parse_dates=["Date"])
    date_to_index = pd.Series(price_data.index, index=price_data["Date"]).to_dict()
    predictions["origin_index"] = predictions["prediction_origin"].map(date_to_index)
    if predictions["origin_index"].isna().any():
        raise ValueError("Could not map one or more prediction origins to dataset dates")
    predictions["origin_index"] = predictions["origin_index"].astype(int)
    horizons = sorted(mean_metrics["horizon"].unique(), key=horizon_number)

    for frame in (metrics, mean_metrics):
        frame["horizon"] = pd.Categorical(
            frame["horizon"], categories=horizons, ordered=True
        )

    sns.set_theme(style="whitegrid", context="notebook")

    for metric, ylabel in (
        ("MAE", "Mean absolute error"),
        ("RMSE", "Root mean squared error"),
        ("MAPE", "Mean absolute percentage error (%)"),
        ("R2", "R²"),
    ):
        plt.figure(figsize=(8, 5))
        sns.lineplot(
            data=mean_metrics,
            x="horizon",
            y=metric,
            hue="model",
            style="model",
            marker="o",
            linewidth=2,
        )
        if metric == "R2":
            plt.axhline(0, color="black", linestyle="--", linewidth=1)
        plt.xlabel("Forecast horizon")
        plt.ylabel(ylabel)
        plt.title(f"{metric} by Forecast Horizon")
        plt.xticks(rotation=45, ha="right")
        save_current_plot(plots_dir / f"{metric.lower()}_by_horizon.png")

    r2_pivot = mean_metrics.pivot(index="model", columns="horizon", values="R2")
    heatmap_width = max(8, len(horizons) * 0.55)
    annotate_heatmap = len(horizons) <= 15
    plt.figure(figsize=(heatmap_width, 3.5))
    sns.heatmap(
        r2_pivot,
        annot=annotate_heatmap,
        fmt=".3f",
        cmap="RdYlGn",
        center=0,
        cbar_kws={"label": "Mean R²"},
    )
    plt.title("Mean R² by Model and Forecast Horizon")
    plt.xlabel("Forecast horizon")
    plt.ylabel("Model")
    plt.xticks(rotation=45, ha="right")
    save_current_plot(plots_dir / "r2_model_horizon_heatmap.png")

    # Show R² for every walk-forward fold, not only the averaged result.
    for model_name in metrics["model"].unique():
        model_metrics = metrics[metrics["model"].eq(model_name)]
        fold_r2 = model_metrics.pivot(index="fold", columns="horizon", values="R2")
        plt.figure(figsize=(heatmap_width, max(3.5, len(fold_r2.index) * 0.7)))
        sns.heatmap(
            fold_r2,
            annot=annotate_heatmap,
            fmt=".3f",
            cmap="RdYlGn",
            center=0,
            cbar_kws={"label": "R²"},
        )
        plt.title(f"{model_name} R² by Walk-Forward Fold and Horizon")
        plt.xlabel("Forecast horizon")
        plt.ylabel("Walk-forward fold")
        plt.xticks(rotation=45, ha="right")
        save_current_plot(plots_dir / f"r2_{model_name.lower()}_by_fold_heatmap.png")

    # Plot actual versus predicted values for every fold in separate panels.
    for model_name in predictions["model"].unique():
        model_predictions = predictions[predictions["model"].eq(model_name)]
        folds = sorted(model_predictions["fold"].unique())
        plot_horizons = [1]
        if len(horizons) > 1:
            plot_horizons.append(horizon_number(horizons[-1]))

        for horizon in plot_horizons:
            ncols = 2
            nrows = (len(folds) + ncols - 1) // ncols
            fig, axes = plt.subplots(
                nrows,
                ncols,
                figsize=(13, 4.2 * nrows),
                squeeze=False,
            )
            axes_flat = axes.ravel()

            for axis, fold in zip(axes_flat, folds):
                fold_predictions = model_predictions[model_predictions["fold"].eq(fold)]
                target_indices = fold_predictions["origin_index"].to_numpy() + horizon
                target_dates = price_data["Date"].iloc[target_indices].to_numpy()
                axis.plot(
                    target_dates,
                    fold_predictions[f"actual_t+{horizon}"],
                    label="Actual",
                    linewidth=1.2,
                )
                axis.plot(
                    target_dates,
                    fold_predictions[f"predicted_t+{horizon}"],
                    label="Predicted",
                    linewidth=1.2,
                )
                axis.set_title(f"Fold {fold}")
                axis.set_xlabel("Target date")
                axis.set_ylabel("Close price")
                axis.tick_params(axis="x", rotation=35)
                axis.legend()

            for axis in axes_flat[len(folds):]:
                axis.remove()

            fig.suptitle(
                f"{model_name} Actual vs Predicted — t+{horizon}, All Folds",
                fontsize=15,
            )
            fig.tight_layout()
            output_file = (
                plots_dir
                / f"{model_name.lower()}_actual_vs_predicted_t{horizon}_target_date_all_folds.png"
            )
            fig.savefig(
                output_file,
                dpi=220,
                bbox_inches="tight",
            )
            plt.close(fig)
            print("Saved:", output_file)

if __name__ == "__main__":
    main()

