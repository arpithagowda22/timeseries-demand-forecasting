# Daily Demand Forecasting

An end-to-end daily demand forecasting pipeline built around doing time series
**correctly** — leakage-safe features, time-ordered validation, and honest
benchmarking against a baseline.

![Forecast vs actual](forecast_vs_actual.png)

## What it does

1. **Generates** a synthetic daily demand series (trend + weekly & yearly
   seasonality + noise) so the script runs out of the box.
2. **Engineers features** that are all known at prediction time:
   - Calendar features with cyclical month encoding
   - Lagged target values (`1, 7, 14, 28` days)
   - Rolling mean/std, **shifted by one day to prevent leakage**
3. **Backtests** a `HistGradientBoostingRegressor` with an **expanding window**
   (walk-forward), forecasting 28 days at a time.
4. **Benchmarks** every fold against a seasonal-naive baseline and reports the
   MAE improvement.

## Why it's done this way

- **No future leakage** — rolling statistics are shifted so a row never sees the
  day it's predicting. This is the single most common bug in time series ML.
- **Time-ordered validation** — random k-fold CV leaks the future into the past.
  An expanding-window backtest mirrors how the model would actually be used.
- **Baseline comparison** — a model that can't beat a seasonal-naive forecast
  isn't earning its complexity. Here it beats the baseline by **~23% MAE** on
  average across folds.

## Run it

```bash
pip install -r requirements.txt
python forecast_demand.py
```

This prints per-fold metrics and writes `forecast_vs_actual.png`.

## Using your own data

Replace `generate_demand_data()` with a loader returning a DataFrame with a
`date` column and a `demand` column (daily frequency); the rest of the pipeline
is unchanged.
