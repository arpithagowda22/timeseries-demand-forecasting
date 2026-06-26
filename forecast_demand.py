"""
forecast_demand.py
------------------
End-to-end daily demand forecasting with a gradient-boosted model.

The emphasis here is on doing time series *correctly*:
    - Calendar + lag + rolling features that never peek into the future
    - Time-ordered (expanding window) backtesting instead of random CV
    - Honest evaluation against a seasonal-naive baseline

Run:  python forecast_demand.py
"""

import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend so the script runs without a display
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

TARGET = "demand"
DATE_COL = "date"

# Lags chosen to capture short-term momentum (1, 7) and yearly-ish weekly cycles.
LAG_DAYS = [1, 7, 14, 28]
ROLL_WINDOWS = [7, 28]


def generate_demand_data(n_days: int = 365 * 3, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic daily demand series with realistic structure:
    upward trend + weekly seasonality + yearly seasonality + noise.

    This stands in for a real sales/traffic table so the script is runnable
    out of the box.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
    t = np.arange(n_days)

    trend = 50 + 0.05 * t
    weekly = 10 * np.sin(2 * np.pi * t / 7)
    yearly = 20 * np.sin(2 * np.pi * t / 365.25)
    noise = rng.normal(0, 5, n_days)

    demand = trend + weekly + yearly + noise
    demand = np.clip(demand, 0, None).round()

    df = pd.DataFrame({DATE_COL: dates, TARGET: demand})
    logger.info(f"Generated demand data | rows={len(df):,} | span={dates[0].date()}..{dates[-1].date()}")
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar features known at prediction time (no leakage risk —
    these are deterministic from the date alone).
    """
    d = pd.to_datetime(df[DATE_COL])
    df["dayofweek"] = d.dt.dayofweek
    df["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    df["month"] = d.dt.month
    df["dayofyear"] = d.dt.dayofyear
    # Cyclical encoding so the model sees Dec(12) and Jan(1) as adjacent.
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    logger.info("Added calendar features")
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lagged and rolling-window features of the target.

    Critical detail: rolling stats are shifted by 1 day so each row only
    uses information available *before* the day being predicted. Forgetting
    this shift is the most common cause of leakage in time series models.
    """
    for lag in LAG_DAYS:
        df[f"lag_{lag}"] = df[TARGET].shift(lag)

    for window in ROLL_WINDOWS:
        shifted = df[TARGET].shift(1)  # exclude the current day
        df[f"roll_mean_{window}"] = shifted.rolling(window).mean()
        df[f"roll_std_{window}"] = shifted.rolling(window).std()

    logger.info(f"Added lag features {LAG_DAYS} and rolling windows {ROLL_WINDOWS}")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature pipeline and drop warm-up rows with NaN lags."""
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    df = add_calendar_features(df)
    df = add_lag_features(df)
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    logger.info(f"Built feature matrix | dropped {before - len(df)} warm-up rows | rows={len(df):,}")
    return df


def seasonal_naive_forecast(history: pd.Series, horizon: int, season: int = 7) -> np.ndarray:
    """
    Baseline: predict each future day using the value from `season` days ago.
    A model that can't beat this isn't earning its complexity.
    """
    last_season = history.iloc[-season:].to_numpy()
    return np.resize(last_season, horizon)


def backtest(df: pd.DataFrame, n_folds: int = 4, horizon: int = 28):
    """
    Expanding-window backtest: repeatedly train on the past and forecast the
    next `horizon` days, walking forward through the series.

    Returns:
        (metrics, last_fold) where `metrics` is a per-fold metrics frame and
        `last_fold` is a DataFrame of date/actual/predicted for the final
        fold, used for plotting.
    """
    feature_cols = [c for c in df.columns if c not in (DATE_COL, TARGET)]
    results = []
    last_fold = None

    # Reserve the tail of the series for n_folds successive test windows.
    total_test = n_folds * horizon
    for fold in range(n_folds):
        test_end = len(df) - (n_folds - fold - 1) * horizon
        test_start = test_end - horizon
        if test_start <= total_test:
            continue

        train = df.iloc[:test_start]
        test = df.iloc[test_start:test_end]

        model = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_depth=6, random_state=42
        )
        model.fit(train[feature_cols], train[TARGET])

        preds = model.predict(test[feature_cols])
        baseline = seasonal_naive_forecast(train[TARGET], horizon=len(test))

        model_mae = mean_absolute_error(test[TARGET], preds)
        base_mae = mean_absolute_error(test[TARGET], baseline)
        rmse = np.sqrt(mean_squared_error(test[TARGET], preds))

        results.append({
            "fold": fold + 1,
            "train_rows": len(train),
            "test_window": f"{test[DATE_COL].iloc[0].date()}..{test[DATE_COL].iloc[-1].date()}",
            "model_mae": round(model_mae, 2),
            "baseline_mae": round(base_mae, 2),
            "rmse": round(rmse, 2),
            "improvement_%": round(100 * (base_mae - model_mae) / base_mae, 1),
        })
        logger.info(
            f"Fold {fold + 1} | model MAE={model_mae:.2f} | baseline MAE={base_mae:.2f} "
            f"| improvement={results[-1]['improvement_%']}%"
        )

        last_fold = pd.DataFrame({
            DATE_COL: test[DATE_COL].to_numpy(),
            "actual": test[TARGET].to_numpy(),
            "predicted": preds,
            "baseline": baseline,
        })

    return pd.DataFrame(results), last_fold


def plot_forecast(last_fold: pd.DataFrame, out_path: str = "forecast_vs_actual.png") -> str:
    """
    Plot the final backtest fold: actual demand vs. model and baseline
    forecasts. Saves a PNG suitable for a README.
    """
    plt.figure(figsize=(11, 5))
    plt.plot(last_fold[DATE_COL], last_fold["actual"], label="Actual", color="#111", linewidth=2)
    plt.plot(last_fold[DATE_COL], last_fold["predicted"], label="Model forecast",
             color="#2563eb", linewidth=2, linestyle="--")
    plt.plot(last_fold[DATE_COL], last_fold["baseline"], label="Seasonal-naive baseline",
             color="#9ca3af", linewidth=1.5, linestyle=":")
    plt.title("Demand forecast vs. actual (final backtest fold)")
    plt.xlabel("Date")
    plt.ylabel("Demand")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    logger.info(f"Saved forecast plot to {out_path}")
    return out_path


def run() -> pd.DataFrame:
    """Run the full pipeline: data -> features -> backtest -> summary."""
    raw = generate_demand_data()
    feats = build_features(raw)
    metrics, last_fold = backtest(feats)
    plot_forecast(last_fold)

    avg_imp = metrics["improvement_%"].mean()
    logger.info(f"Backtest complete | avg improvement over seasonal-naive = {avg_imp:.1f}%")
    print("\n=== Backtest results ===")
    print(metrics.to_string(index=False))
    return metrics


if __name__ == "__main__":
    run()
