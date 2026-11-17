# Improving Deep Learning Methods for Stock Price Forecasting

This project compares deep-learning architectures and feature sets for multi-step stock-price forecasting. The first experiment reproduces the CS435 LSTM baseline and evaluates a GRU under the same conditions. The second experiment adds a CNN-LSTM and trailing technical indicators.

## Experiment 1: LSTM vs. GRU

- Dataset: AAPL daily OHLCV data from 2010 onward
- Inputs: 30 trading days of `Open`, `High`, `Low`, `Close`, and `Volume`
- Outputs: the next five `Close` values (`t+1` through `t+5`)
- Scaling: `MinMaxScaler`, fit separately inside each training fold
- Validation: five expanding walk-forward folds with a 60% initial training period
- Metrics: MAE, RMSE, MAPE, and R² for every forecast horizon
- Training: up to 100 epochs with validation-based early stopping, batch size 32, Adam learning rate 0.001

Both architectures use 64 recurrent units, a 32-unit ReLU layer, and an output layer matching the forecast horizon. This keeps the comparison focused on the recurrent architecture.

## Experiment 2: CNN-LSTM and technical features

- Additional architectures: causal 1D convolution followed by an LSTM, and an LSTM with sequence output followed by a causal 1D convolution
- Additional features: daily return, 5-day SMA, 20-day SMA, 14-day RSI, and 10-day rolling volatility
- All indicators are trailing-only and are scaled inside each training fold
- The same walk-forward folds, forecast horizon, and regression metrics are used for comparison

Run the OHLCV architecture comparison:

```powershell
python run_experiments.py --models lstm gru cnn_lstm --feature-set ohlcv --output-dir results/video2_ohlcv
```

Run the technical-feature GRU comparison:

```powershell
python run_experiments.py --models gru --feature-set technical --output-dir results/video2_technical
```

Generate plots for either experiment folder, then combine the summaries:

```powershell
python plot_results.py --results-dir results/video2_ohlcv
python plot_results.py --results-dir results/video2_technical
python summarize_video2.py results/video2_ohlcv results/video2_technical
```

For a one-feature-at-a-time ablation study, use `return`, `sma5`, `sma20`,
`rsi14`, or `volatility10` as the feature set. Each option adds only that
indicator to the original OHLCV inputs.

For CNN-LSTM kernel-size comparisons, use `--cnn-kernel-size 3`, `5`, or `10`.

## Multi-stock evaluation

The batch runner scans `data/` for CSVs with daily `Date`, `Open`, `High`,
`Low`, `Close`, and `Volume` columns. It skips unrelated fundamentals files,
then evaluates every compatible stock with the same pipeline:

```powershell
python run_multi_stock.py --models lstm gru cnn_lstm --output-dir results/multi_stock
python plot_multi_stock.py --results-dir results/multi_stock
```

The scatter plot compares each model's average R² across forecast horizons for
each stock. The data files must contain daily price history; annual fundamentals
tables such as `ticker,fiscal_year,...` are not valid inputs for this experiment.

For strict cross-stock generalization, use leave-one-stock-out evaluation. The
held-out stock is excluded from model fitting and scaling, then tested on its
later time block:

```powershell
python run_leave_one_stock_out.py --models lstm gru cnn_lstm lstm_cnn
python plot_loso_results.py
```

## Running the project

Use the Python environment that contains TensorFlow, pandas, NumPy, and scikit-learn:

```powershell
python run_experiments.py
python plot_results.py
```

The default run forecasts five trading days. To evaluate a longer horizon while preserving the five-day outputs, use a separate output directory:

```powershell
python run_experiments.py --forecast-days 30 --output-dir results/horizon_30
python plot_results.py --results-dir results/horizon_30
```

The history length is configurable independently from the forecast horizon. For example, compare 30, 50, and 60 historical trading days for a 30-day forecast:

```powershell
python run_experiments.py --input-days 50 --forecast-days 30 --output-dir results/history_50_horizon_30
```

For a quick smoke test:

```powershell
python run_experiments.py --epochs 2 --verbose 0
```

Outputs are written to `results/`:

- `walk_forward_metrics.csv`: metrics for every model, fold, and horizon
- `mean_metrics_by_model_horizon.csv`: averaged comparison table
- `predictions.csv`: inverse-scaled predictions used for plots
- `plots/`: report-ready comparison figures
