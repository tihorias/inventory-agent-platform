"""Training features for the demand model, built from actual sales history.

These are EXACTLY the 14 features the forecaster builds at prediction time
(forecast.lightgbm_forecast). Keeping one definition per feature, and a test
that compares both paths (tests/ml/test_training.py), prevents training /
serving skew: a model trained on features computed one way and served with
features computed another way silently gets worse.

    lag_7, lag_14, lag_28        units 7/14/28 days earlier
    rolling_mean_7, _28          mean of the previous 7/28 days, only when all
                                 of them exist (same rule as the notebook)
    sell_price, price_missing    that day's price
    month, day_of_week, day_of_month, is_weekend, snap_CA, event_type_1
    item_id                      categorical
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .forecast import FEATURES

EVENT_TYPES = ["Cultural", "National", "None", "Religious", "Sporting"]


def build_training_frame(history: pd.DataFrame, calendar: pd.DataFrame,
                         drop_incomplete: bool = True) -> pd.DataFrame:
    """One row per (store, item, date) with the features and the target `units`.

    history:  store_id, item_id, date, units, sell_price
    calendar: date, is_snap_day, event_type
    drop_incomplete: drop rows whose lag/rolling features can't be computed
                     yet (each series' first 28 days).
    """
    h = history.copy()
    h["date"] = pd.to_datetime(h["date"])
    h = h.sort_values(["store_id", "item_id", "date"])

    # Re-index every series onto a continuous daily calendar, so "7 rows back"
    # really means "7 days back" even if a day is missing.
    frames = []
    for (store, item), g in h.groupby(["store_id", "item_id"], sort=False):
        days = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
        g = g.set_index("date").reindex(days)
        g.index.name = "date"
        g["store_id"], g["item_id"] = store, item
        units = g["units"].astype(float)
        for k in (7, 14, 28):
            g[f"lag_{k}"] = units.shift(k)
        prev = units.shift(1)
        # min_periods = window: NaN unless every day in the window exists.
        g["rolling_mean_7"] = prev.rolling(7, min_periods=7).mean()
        g["rolling_mean_28"] = prev.rolling(28, min_periods=28).mean()
        frames.append(g.reset_index())
    f = pd.concat(frames, ignore_index=True)

    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal["event_type"] = cal["event_type"].fillna("None").replace("", "None")
    f = f.merge(cal[["date", "is_snap_day", "event_type"]], on="date", how="left")

    f["sell_price"] = f["sell_price"].astype(float)
    f["price_missing"] = f["sell_price"].isna().astype(int)
    f["month"] = f["date"].dt.month
    f["day_of_week"] = f["date"].dt.day_of_week  # Monday = 0, like Timestamp.day_of_week
    f["day_of_month"] = f["date"].dt.day
    f["is_weekend"] = (f["day_of_week"] >= 5).astype(int)
    f["snap_CA"] = f["is_snap_day"].fillna(False).astype(bool).astype(int)
    f["event_type_1"] = pd.Categorical(f["event_type"].fillna("None"), categories=EVENT_TYPES)

    f = f[f["units"].notna()]  # only real days are training targets
    if drop_incomplete:
        f = f.dropna(subset=["lag_28", "rolling_mean_28"])
    return f.reset_index(drop=True)


def to_model_matrix(frame: pd.DataFrame, item_categories: list[str]) -> pd.DataFrame:
    """The feature matrix in the model's column order and categorical types."""
    x = frame.copy()
    x["item_id"] = pd.Categorical(x["item_id"].where(x["item_id"].isin(item_categories)),
                                  categories=item_categories)
    x["event_type_1"] = pd.Categorical(x["event_type_1"].astype(str), categories=EVENT_TYPES)
    return x[FEATURES]


def distribution_profile(values: pd.Series, n_bins: int = 10) -> dict:
    """Quantile bin edges + shares of a reference sample, for PSI drift checks
    later (monitoring compares new data against this training snapshot)."""
    v = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(v) == 0:
        return {"edges": [], "shares": []}
    edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        edges = np.array([v.min(), v.min() + 1.0])
    counts, _ = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)
    return {"edges": edges.round(6).tolist(), "shares": (counts / counts.sum()).round(6).tolist()}


def psi(profile: dict, values: pd.Series, eps: float = 1e-4) -> float:
    """Population Stability Index of `values` against a reference profile.

    PSI = sum((cur - ref) * ln(cur / ref)) over the reference bins.
    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift.
    """
    edges = np.asarray(profile.get("edges") or [], dtype=float)
    ref = np.asarray(profile.get("shares") or [], dtype=float)
    v = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(edges) < 2 or len(v) == 0:
        return float("nan")
    counts, _ = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)
    cur = counts / counts.sum()
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))
