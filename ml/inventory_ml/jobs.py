"""The two ML steps of the inventory_agent_pipeline DAG.

Each function processes a list of business dates IN ORDER and replaces those
dates' partitions, so the steps are safe to retry and to backfill.

    run_forecasts(dates)      gold.fct_daily_sales -> gold.demand_forecast
                                                     + ops.forecast_selection
    run_replenishment(dates)  forecasts + actual sales + yesterday's stock
                              -> gold.inventory_position, gold.open_orders,
                                 gold.reorder_recommendations

They run inside the Airflow worker's separate ML virtualenv (see
airflow/Dockerfile), so their libraries never clash with Airflow's own.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd

from . import forecast, registry
from .inventory import simulate_day
from .policy import QNetwork
from .warehouse import Warehouse

log = logging.getLogger(__name__)

HISTORY_DAYS = 120  # enough for the 56-day backtest + the 28-day lags
FORECAST_MODEL_NAME = "lgbm_demand"


def _wh(cfg: dict) -> Warehouse:
    return Warehouse(cfg["project"], cfg.get("env", "dev"), cfg.get("bq_location", "US"))


def _as_dates(dates) -> list[date]:
    return sorted({d if isinstance(d, date) else date.fromisoformat(d) for d in dates})


# -----------------------------------------------------------------------------
# Step 1: forecasts
# -----------------------------------------------------------------------------
def load_forecast_inputs(wh: Warehouse, d: date):
    start = d - timedelta(days=HISTORY_DAYS)
    history = wh.query(f"""
        SELECT store_id, item_id, sale_date AS date, units
        FROM {wh.table('gold', 'fct_daily_sales')}
        WHERE sale_date BETWEEN @start AND @d
    """, start=start, d=d)
    # Last known price per series up to d (no peeking at later price changes).
    prices = wh.query(f"""
        SELECT store_id, item_id,
               ARRAY_AGG(sell_price IGNORE NULLS ORDER BY sale_date DESC LIMIT 1)[SAFE_OFFSET(0)]
                 AS sell_price
        FROM {wh.table('gold', 'fct_daily_sales')}
        WHERE sale_date BETWEEN @start AND @d
        GROUP BY store_id, item_id
    """, start=start, d=d)
    calendar = wh.query(f"""
        SELECT date_key AS date, is_snap_day, event_type
        FROM {wh.table('gold', 'dim_date')}
        WHERE date_key BETWEEN @start AND @end
    """, start=start, end=d + timedelta(days=forecast.HORIZON + 1))
    # BigQuery DATE columns arrive as the `dbdate` dtype; normalise to datetime.
    history["date"] = pd.to_datetime(history["date"].astype(str))
    calendar["date"] = pd.to_datetime(calendar["date"].astype(str))
    history["units"] = history["units"].astype(float)
    prices["sell_price"] = prices["sell_price"].astype(float)
    return history, prices, calendar


def run_forecasts(dates, cfg: dict) -> list[dict]:
    wh = _wh(cfg)
    # The champion from the model registry (GCS pointer); falls back to the
    # bundled v1 if none has been promoted yet.
    model_file, version = registry.champion_model_file(cfg["project"], cfg.get("models_bucket"))
    model_version = f"{FORECAST_MODEL_NAME}_{version}"
    log.info("Forecasting with %s (%s)", model_version, model_file or "bundled")
    summary = []
    for d in _as_dates(dates):
        history, prices, calendar = load_forecast_inputs(wh, d)
        if history.empty or history["date"].max().date() != d:
            raise RuntimeError(f"No gold sales for {d}: run daily_batch_pipeline for that day first")
        fc, selection = forecast.forecast_all(history, prices, calendar, d,
                                              model_dir=cfg.get("model_dir", forecast.DEFAULT_MODEL_DIR),
                                              model_file=model_file)
        fc.insert(0, "as_of_date", d)
        fc["model_version"] = model_version
        selection.insert(0, "as_of_date", d)
        n = wh.write_partition(fc, "gold", "demand_forecast", d)
        wh.write_partition(selection, "ops", "forecast_selection", d)
        methods = selection["method"].value_counts().to_dict()
        log.info("%s: %s forecast rows, methods %s", d, n, methods)
        summary.append({"date": d.isoformat(), "rows": n, "methods": methods, "model": model_version,
                        "history_days": int(selection["history_days"].iloc[0]) if len(selection) else 0})
    return summary


# -----------------------------------------------------------------------------
# Step 2: inventory simulation + DQN decisions
# -----------------------------------------------------------------------------
def run_replenishment(dates, cfg: dict) -> list[dict]:
    wh = _wh(cfg)
    network = QNetwork(cfg.get("model_dir", forecast.DEFAULT_MODEL_DIR))
    scenario = cfg.get("scenario", "normal")
    summary = []
    for d in _as_dates(dates):
        prev_day = d - timedelta(days=1)
        demand = wh.query(f"""
            SELECT store_id, item_id, units FROM {wh.table('gold', 'fct_daily_sales')}
            WHERE sale_date = @d
        """, d=d)
        forecasts = wh.query(f"""
            SELECT store_id, item_id, horizon_day, forecast_units
            FROM {wh.table('gold', 'demand_forecast')} WHERE as_of_date = @d
        """, d=d)
        prev = wh.query(f"""
            SELECT store_id, item_id, on_hand_end FROM {wh.table('gold', 'inventory_position')}
            WHERE as_of_date = @p
        """, p=prev_day)
        orders = wh.query(f"""
            SELECT order_id, store_id, item_id, supplier, quantity, order_date,
                   expected_arrival_date, actual_arrival_date
            FROM {wh.table('gold', 'open_orders')} WHERE as_of_date = @p
        """, p=prev_day)
        # Only used for series without yesterday's position (the first day).
        seed = wh.query(f"""
            SELECT store_id, item_id, AVG(units) AS avg_daily_units
            FROM {wh.table('gold', 'fct_daily_sales')}
            WHERE sale_date BETWEEN @start AND @d
            GROUP BY store_id, item_id
        """, start=d - timedelta(days=27), d=d)
        for col in ("order_date", "expected_arrival_date", "actual_arrival_date"):
            orders[col] = pd.to_datetime(orders[col].astype(str)).dt.date
        if forecasts.empty:
            raise RuntimeError(f"No forecasts for {d}: the forecast task must run first")

        out = simulate_day(d, demand, forecasts, prev, orders, seed, network, scenario,
                           trust_overdue=bool(cfg.get("trust_overdue", False)),
                           gap_rule=bool(cfg.get("gap_rule", False)))
        wh.write_partition(out["positions"], "gold", "inventory_position", d)
        wh.write_partition(out["open_orders"], "gold", "open_orders", d)
        wh.write_partition(out["recommendations"], "gold", "reorder_recommendations", d)

        pos, rec = out["positions"], out["recommendations"]
        day = {
            "date": d.isoformat(),
            "series": len(pos),
            "seeded": bool(pos["is_seeded"].all()),
            "stockouts": int(pos["is_stockout"].sum()),
            "lost_sales_units": int(pos["lost_sales_units"].sum()),
            "fill_rate": round(float(pos["sold_units"].sum() / max(pos["demand_units"].sum(), 1)), 4),
            "orders": int((rec["order_units"] > 0).sum()),
            "guard_overrides": int(rec["guard_changed"].sum()),
            "actions": rec["action"].value_counts().to_dict(),
        }
        log.info("%s: %s", d, day)
        summary.append(day)
    return summary


def last_processed_date(cfg: dict) -> str | None:
    """Most recent day with a simulated inventory position, or None."""
    wh = _wh(cfg)
    df = wh.query(f"SELECT MAX(as_of_date) AS d FROM {wh.table('gold', 'inventory_position')}")
    value = df["d"].iloc[0] if len(df) else None
    return None if value is None or pd.isna(value) else pd.Timestamp(value).date().isoformat()
