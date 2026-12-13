"""28-day demand forecasts for every store-item series, in one pass.

The model is the LightGBM regressor from the Inventory Optimization Agent
notebook (same 14 features: lags, rolling means, price, calendar, SNAP,
event type). The dashboard version forecast ONE series at a time, building a
one-row DataFrame per day - fine for a click in a UI, too slow for 2,000
series every night. This module does the same RECURSIVE forecast for all
series at once:

    for h in 1..28:
        build the feature matrix for day cutoff+h   (one row per series)
        predict all rows in one call
        write the predictions back as "known" values, so day h+1's lags
        and rolling means can use them

28 predict calls instead of 56,000. tests/ml/test_forecast.py checks the
numbers match the original one-series code.

The model file is LightGBM's NATIVE TEXT format, not the notebook's pickle.
A pickle only loads with the exact lightgbm + scikit-learn versions that
wrote it; the text format is stable across versions, and it stores the
categorical mappings (`pandas_categorical`) the model needs.

Method selection
----------------
Like the dashboard, each series picks the method with the lowest WAPE on
a 28-day backtest just before the cutoff:
    lightgbm         - the project model (recursive)
    weekday_profile  - mean of the last 8 same weekdays
    moving_average   - flat mean of the last 28 days
The backtest needs 56 days of history; with less, every series uses
LightGBM (or the moving average if there are fewer than 28 days).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
LGBM_MODEL_FILE = "lgbm_demand_v1.txt"

HORIZON = 28
FEATURES = ["item_id", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28",
            "sell_price", "price_missing", "month", "day_of_week", "day_of_month",
            "is_weekend", "snap_CA", "event_type_1"]
METHODS = ["lightgbm", "weekday_profile", "moving_average"]


@lru_cache(maxsize=4)
def load_booster(model_path: str):
    """Load the LightGBM booster once per process (it's ~1.4 MB of trees)."""
    import lightgbm as lgb  # imported lazily: only the forecast step needs it

    booster = lgb.Booster(model_file=model_path)
    item_cats, event_cats = booster.pandas_categorical
    return booster, list(item_cats), list(event_cats)


def model_path(model_dir: str | Path = DEFAULT_MODEL_DIR) -> str:
    return str(Path(model_dir) / LGBM_MODEL_FILE)


# -----------------------------------------------------------------------------
# Input preparation
# -----------------------------------------------------------------------------
def to_matrix(history: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Long sales history -> wide matrix (rows = series, columns = dates).

    history columns: store_id, item_id, date, units.
    Only dates up to and including the cutoff are kept (no peeking ahead).
    """
    h = history.copy()
    h["date"] = pd.to_datetime(h["date"])
    h = h[h["date"] <= cutoff]
    wide = h.pivot_table(index=["store_id", "item_id"], columns="date", values="units",
                         aggfunc="sum")
    dates = pd.date_range(wide.columns.min(), cutoff, freq="D")
    # A missing day inside the range is a gap in the data, not zero sales:
    # leave it NaN so the features treat it the same way the notebook did.
    wide = wide.reindex(columns=dates).astype(float)
    return wide, dates


def _calendar_lookup(calendar: pd.DataFrame) -> pd.DataFrame:
    """calendar columns: date, is_snap_day (CA), event_type (may be null)."""
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal["event_type"] = cal["event_type"].fillna("None").replace("", "None")
    return cal.set_index("date")


# -----------------------------------------------------------------------------
# Recursive LightGBM
# -----------------------------------------------------------------------------
def lightgbm_forecast(wide: pd.DataFrame, prices: pd.Series, calendar: pd.DataFrame,
                      cutoff: pd.Timestamp, horizon: int = HORIZON,
                      model_dir: str | Path = DEFAULT_MODEL_DIR,
                      model_file: str | None = None) -> np.ndarray:
    """Return an array (n_series, horizon) of recursive LightGBM forecasts.

    wide:    rows = (store_id, item_id), columns = consecutive dates <= cutoff
    prices:  sell price per series for the horizon (same index as `wide`);
             NaN means "not on sale" and sets price_missing = 1
    """
    booster, item_cats, event_cats = load_booster(model_file or model_path(model_dir))
    cal = _calendar_lookup(calendar)

    n = len(wide)
    # `known` holds history followed by the forecasts as they are produced.
    history_days = wide.shape[1]
    known = np.full((n, history_days + horizon), np.nan)
    known[:, :history_days] = wide.to_numpy(dtype=float)

    items = wide.index.get_level_values("item_id")
    # Items the model never saw are passed as missing, exactly like the dashboard.
    item_feature = pd.Categorical([i if i in item_cats else np.nan for i in items],
                                  categories=item_cats)
    price = prices.reindex(wide.index).to_numpy(dtype=float)

    out = np.zeros((n, horizon))
    for h in range(horizon):
        col = history_days + h  # column of the day being predicted
        date = cutoff + pd.Timedelta(days=h + 1)
        if date not in cal.index:
            raise ValueError(f"Calendar does not cover {date.date()}")
        day = cal.loc[date]

        def lag(k):
            j = col - k
            return known[:, j] if j >= 0 else np.full(n, np.nan)

        def rolling(window):
            if col - window < 0:
                return np.full(n, np.nan)
            block = known[:, col - window:col]
            # The notebook only computes a rolling mean when ALL days exist.
            return np.where(np.isnan(block).any(axis=1), np.nan, block.mean(axis=1))

        x = pd.DataFrame({
            "item_id": item_feature,
            "lag_7": lag(7), "lag_14": lag(14), "lag_28": lag(28),
            "rolling_mean_7": rolling(7), "rolling_mean_28": rolling(28),
            "sell_price": price,
            "price_missing": np.isnan(price).astype(int),
            "month": date.month, "day_of_week": date.day_of_week, "day_of_month": date.day,
            "is_weekend": int(date.day_of_week >= 5),
            "snap_CA": int(bool(day["is_snap_day"])),
            "event_type_1": pd.Categorical([day["event_type"]] * n, categories=event_cats),
        })[FEATURES]
        pred = np.maximum(booster.predict(x), 0.0)
        known[:, col] = pred
        out[:, h] = pred
    return out


# -----------------------------------------------------------------------------
# Benchmark methods
# -----------------------------------------------------------------------------
def moving_average_forecast(wide: pd.DataFrame, horizon: int = HORIZON) -> np.ndarray:
    level = np.nanmean(wide.to_numpy(dtype=float)[:, -28:], axis=1)
    return np.repeat(np.nan_to_num(level)[:, None], horizon, axis=1)


def weekday_profile_forecast(wide: pd.DataFrame, cutoff: pd.Timestamp,
                             horizon: int = HORIZON) -> np.ndarray:
    recent = wide.iloc[:, -56:]
    values = recent.to_numpy(dtype=float)
    weekdays = np.array([d.day_of_week for d in recent.columns])
    overall = np.nanmean(values, axis=1)
    out = np.zeros((len(wide), horizon))
    for h in range(horizon):
        dow = (cutoff + pd.Timedelta(days=h + 1)).day_of_week
        cols = weekdays == dow
        profile = np.nanmean(values[:, cols], axis=1) if cols.any() else overall
        out[:, h] = np.where(np.isnan(profile), overall, profile)
    return np.nan_to_num(out)


def _wape(forecast: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Weighted absolute percentage error per series (inf when no sales)."""
    mask = ~np.isnan(actual)
    err = np.where(mask, np.abs(forecast - np.nan_to_num(actual)), 0.0).sum(axis=1)
    total = np.where(mask, np.nan_to_num(actual), 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, err / total, np.inf)


def _run(method, wide, prices, calendar, cutoff, model_dir, model_file=None):
    if method == "lightgbm":
        return lightgbm_forecast(wide, prices, calendar, cutoff, model_dir=model_dir, model_file=model_file)
    if method == "weekday_profile":
        return weekday_profile_forecast(wide, cutoff)
    return moving_average_forecast(wide)


# -----------------------------------------------------------------------------
# Public entry point
# -----------------------------------------------------------------------------
def forecast_all(history: pd.DataFrame, prices: pd.DataFrame, calendar: pd.DataFrame,
                 cutoff, model_dir: str | Path = DEFAULT_MODEL_DIR,
                 select: bool = True,
                 model_file: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast the 28 days after `cutoff` for every series in `history`.

    history:  store_id, item_id, date, units      (daily actual sales)
    prices:   store_id, item_id, sell_price       (price to assume going forward)
    calendar: date, is_snap_day, event_type       (must cover cutoff+28 days)
    model_file: a specific LightGBM model file (e.g. the current champion
                downloaded from the registry); default = the bundled v1

    Returns (forecasts, selection):
      forecasts: store_id, item_id, forecast_date, horizon_day, forecast_units, method
      selection: store_id, item_id, method, wape_lightgbm, wape_weekday_profile,
                 wape_moving_average, history_days
    """
    cutoff = pd.Timestamp(cutoff)
    wide, dates = to_matrix(history, cutoff)
    price_series = prices.set_index(["store_id", "item_id"])["sell_price"]
    history_days = len(dates)

    scores = {m: np.full(len(wide), np.nan) for m in METHODS}
    if select and history_days >= 2 * HORIZON:
        # Backtest: pretend the cutoff was 28 days earlier and score each method.
        check_cutoff = cutoff - pd.Timedelta(days=HORIZON)
        past = wide.loc[:, :check_cutoff]
        actual = wide.loc[:, check_cutoff + pd.Timedelta(days=1):].to_numpy(dtype=float)
        for m in METHODS:
            scores[m] = _wape(_run(m, past, price_series, calendar, check_cutoff, model_dir, model_file), actual)
        stacked = np.vstack([scores[m] for m in METHODS])  # (methods, series)
        # argmin picks the FIRST method on ties (all inf for zero-sales series),
        # i.e. LightGBM - same as the dashboard's min() over the dict.
        choice = np.array(METHODS)[np.argmin(stacked, axis=0)]
    else:
        default = "lightgbm" if history_days >= HORIZON else "moving_average"
        choice = np.array([default] * len(wide))

    # Run each chosen method once over all series (vectorised), then keep the
    # row from the method each series chose.
    preds = {m: _run(m, wide, price_series, calendar, cutoff, model_dir, model_file)
             for m in set(choice)}
    values = np.vstack([preds[c][i] for i, c in enumerate(choice)]) if len(wide) else np.zeros((0, HORIZON))

    stores = wide.index.get_level_values("store_id")
    items = wide.index.get_level_values("item_id")
    horizon_dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    forecasts = pd.DataFrame({
        "store_id": np.repeat(stores, HORIZON),
        "item_id": np.repeat(items, HORIZON),
        "forecast_date": np.tile(horizon_dates.date, len(wide)),
        "horizon_day": np.tile(np.arange(1, HORIZON + 1), len(wide)),
        "forecast_units": np.round(values.ravel(), 4),
        "method": np.repeat(choice, HORIZON),
    })
    selection = pd.DataFrame({
        "store_id": stores, "item_id": items, "method": choice,
        **{f"wape_{m}": np.round(np.where(np.isinf(scores[m]), np.nan, scores[m]), 4)
           for m in METHODS},
        "history_days": history_days,
    })
    return forecasts, selection


def model_info(model_dir: str | Path = DEFAULT_MODEL_DIR) -> dict:
    meta_path = Path(model_dir) / "lgbm_demand_v1.json"
    return json.loads(meta_path.read_text()) if meta_path.exists() else {}
