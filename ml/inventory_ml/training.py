"""Train and evaluate the demand model (champion / challenger).

Evaluation mirrors production: forecasts are produced RECURSIVELY for 28
days from a cutoff (exactly how forecast.py runs every night) and scored
against what actually sold. A model that only looks good one day ahead, but
drifts over 28 days, is caught here.

    holdout   = the last 28 days of gold history
    challenger = trained on everything before the holdout
    champion   = the model currently used in production
    both forecast the holdout from the same cutoff -> compare WAPE
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import forecast
from .features import EVENT_TYPES, build_training_frame, distribution_profile, to_model_matrix

DEFAULT_PARAMS = {
    # Same family of settings as the notebook's LGBMRegressor, written as
    # native LightGBM parameters.
    "objective": "tweedie",          # counts with many zeros: better than plain L2
    "tweedie_variance_power": 1.2,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 42,
    "verbose": -1,
}
NUM_BOOST_ROUND = 600


@dataclass
class TrainResult:
    model_file: str
    params: dict
    num_boost_round: int
    train_rows: int
    train_start: str
    train_end: str
    item_categories: list[str]
    feature_importance: dict
    reference: dict = field(default_factory=dict)


def train(history: pd.DataFrame, calendar: pd.DataFrame, train_end, out_file: str,
          params: dict | None = None, num_boost_round: int = NUM_BOOST_ROUND) -> TrainResult:
    """Fit LightGBM on all history up to and including `train_end`."""
    import lightgbm as lgb

    train_end = pd.Timestamp(train_end)
    frame = build_training_frame(history[pd.to_datetime(history["date"]) <= train_end], calendar)
    items = sorted(frame["item_id"].unique())
    x = to_model_matrix(frame, items)
    y = frame["units"].astype(float)
    params = {**DEFAULT_PARAMS, **(params or {})}
    booster = lgb.train(params, lgb.Dataset(x, y, categorical_feature=["item_id", "event_type_1"]),
                        num_boost_round=num_boost_round)
    booster.save_model(out_file)  # native text: stores the categorical mappings too
    importance = dict(zip(booster.feature_name(), booster.feature_importance("gain").round(1).tolist()))
    return TrainResult(
        model_file=out_file, params=params, num_boost_round=num_boost_round, train_rows=len(frame),
        train_start=str(frame["date"].min().date()), train_end=str(train_end.date()),
        item_categories=items, feature_importance=importance,
        # Snapshot of what "normal" data looked like, for drift monitoring.
        reference={"units": distribution_profile(frame["units"]),
                   "sell_price": distribution_profile(frame["sell_price"])},
    )


def evaluate(model_file: str, history: pd.DataFrame, calendar: pd.DataFrame, cutoff,
             horizon: int = forecast.HORIZON) -> dict:
    """Recursive 28-day forecast from `cutoff` for every series, scored on actuals.

    history must contain actuals up to cutoff + horizon (the holdout) and
    sell_price (the last known price before the cutoff is used, like
    production).
    """
    cutoff = pd.Timestamp(cutoff)
    h = history.copy()
    h["date"] = pd.to_datetime(h["date"])
    past = h[h["date"] <= cutoff]
    wide, _ = forecast.to_matrix(past[["store_id", "item_id", "date", "units"]], cutoff)
    prices = (past.dropna(subset=["sell_price"]).sort_values("date")
              .groupby(["store_id", "item_id"])["sell_price"].last())
    pred = forecast.lightgbm_forecast(wide, prices, calendar, cutoff, horizon, model_file=model_file)

    days = pd.date_range(cutoff + pd.Timedelta(days=1), periods=horizon, freq="D")
    actual = (h[h["date"].isin(days)].pivot_table(index=["store_id", "item_id"], columns="date",
                                                  values="units", aggfunc="sum")
              .reindex(index=wide.index, columns=days).to_numpy(dtype=float))
    return metrics(pred, actual)


def metrics(pred: np.ndarray, actual: np.ndarray) -> dict:
    """WAPE overall and per week, bias, MAE (NaN actuals are ignored)."""
    mask = ~np.isnan(actual)
    a = np.where(mask, actual, 0.0)
    p = np.where(mask, pred, 0.0)
    total = a.sum()

    def wape(cols):
        sub_a, sub_p = a[:, cols], p[:, cols]
        return float(np.abs(sub_p - sub_a).sum() / max(sub_a.sum(), 1e-9))

    out = {
        "wape": float(np.abs(p - a).sum() / max(total, 1e-9)),
        "bias": float((p - a).sum() / max(total, 1e-9)),   # >0 over-forecast, <0 under
        "mae": float(np.abs(p - a).sum() / max(mask.sum(), 1)),
        "series": int(actual.shape[0]),
        "actual_units": float(total),
    }
    for w in range(actual.shape[1] // 7):
        out[f"wape_week{w + 1}"] = wape(slice(7 * w, 7 * (w + 1)))
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in out.items()}


@dataclass
class Decision:
    promote: bool
    reason: str


def decide(challenger: dict, champion: dict | None, min_improvement: float = 0.01,
           max_abs_bias: float = 0.25) -> Decision:
    """Promotion policy: better WAPE by a margin, and not badly biased.

    The margin avoids swapping models over noise; the bias guard stops a model
    that wins on WAPE by systematically under-forecasting (which in
    replenishment means stockouts).
    """
    if abs(challenger["bias"]) > max_abs_bias:
        return Decision(False, f"challenger bias {challenger['bias']:+.3f} exceeds ±{max_abs_bias}")
    if champion is None:
        return Decision(True, "no champion yet")
    target = champion["wape"] * (1 - min_improvement)
    if challenger["wape"] <= target:
        return Decision(True, f"WAPE {challenger['wape']:.4f} vs champion {champion['wape']:.4f} "
                              f"(needed <= {target:.4f})")
    return Decision(False, f"WAPE {challenger['wape']:.4f} not better than champion "
                           f"{champion['wape']:.4f} by {min_improvement:.0%}")


__all__ = ["DEFAULT_PARAMS", "EVENT_TYPES", "Decision", "TrainResult", "decide", "evaluate", "metrics", "train"]
