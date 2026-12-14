"""Daily inventory simulation: the "world" the reorder agent acts in.

M5 has sales and prices but no stock levels, so the platform SIMULATES the
stock of every store-item, driven by the REAL sales of each replayed day:

    run for M5 date d
    ─────────────────
    1. start from yesterday's closing stock         (or seed 7 days of cover)
    2. receive open orders whose arrival date <= d  (supplier deliveries)
    3. sell min(stock, actual demand); the rest are lost sales (stockouts)
    4. forecast the next 28 days (cutoff d)          (forecast.py)
    5. ask the DQN policy what to order for tomorrow  (policy.py)
    6. place that order: arrival = d + 1 + lead time (+ random delays)

Every step is deterministic for a given input (random lead times are seeded
from store, item and order date), so re-running a day gives the same result
- the same idempotency rule the Spark pipeline follows.

Pure pandas/NumPy: no BigQuery here, so the logic is unit-testable.
"""

from __future__ import annotations

import hashlib
import math
from datetime import timedelta

import numpy as np
import pandas as pd

from .policy import QNetwork, recommend
from .simulator import SUPPLIERS

INITIAL_COVERAGE_DAYS = 7  # same starting cover as the notebook environment
MAX_COVER_DAYS = 28  # overstock rule (see policy.recommend)

# Extra delay on top of the normal lead time (copied from the simulator):
# probability of a disruption event and the max extra days, by scenario.
DISRUPTION_DELAY = {
    "offshore": {"normal": (0.10, 3), "moderate": (0.30, 7), "severe": (0.60, 14)},
    "domestic": {"normal": (0.04, 2), "moderate": (0.12, 4), "severe": (0.25, 7)},
}
_MIN_EXTRA = {"offshore": 2, "domestic": 1}


def _rng(*parts) -> np.random.Generator:
    """A random generator seeded from text, so the same order always gets the
    same lead time no matter when or how often the day is processed."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def sample_lead_time(supplier: str, scenario: str, store_id: str, item_id: str,
                     order_date, suppliers: dict | None = None) -> tuple[int, int]:
    """(expected lead days, actual lead days) for one order.

    Mirrors DQNInventoryEnvironment.step: normal lead time, plus an optional
    disruption delay, plus an occasional reliability failure (3-7 days).
    """
    cfg = (suppliers or SUPPLIERS)[supplier]
    rng = _rng(store_id, item_id, order_date, supplier)
    lead = max(1, int(round(rng.normal(cfg.lead_time_mean, cfg.lead_time_std))))
    probability, max_extra = DISRUPTION_DELAY[supplier][scenario]
    if rng.random() < probability:
        lead += int(rng.integers(_MIN_EXTRA[supplier], max_extra + 1))
    if rng.random() > cfg.reliability:
        lead += int(rng.integers(3, 8))
    return int(cfg.lead_time_mean), lead


def simulate_day(
    as_of_date,
    demand: pd.DataFrame,
    forecasts: pd.DataFrame,
    prev_positions: pd.DataFrame,
    open_orders: pd.DataFrame,
    seed_daily_rate: pd.DataFrame,
    network: QNetwork,
    scenario: str = "normal",
    trust_overdue: bool = False,
    suppliers: dict | None = None,
    gap_rule: bool = False,
) -> dict[str, pd.DataFrame]:
    """Advance the simulated inventory by one day and decide tomorrow's orders.

    demand:           store_id, item_id, units          (actual sales on d)
    forecasts:        store_id, item_id, horizon_day, forecast_units (cutoff d)
    prev_positions:   store_id, item_id, on_hand_end    (end of d-1; may be empty)
    open_orders:      order_id, store_id, item_id, supplier, quantity, order_date,
                      expected_arrival_date, actual_arrival_date (open at end of d-1)
    seed_daily_rate:  store_id, item_id, avg_daily_units (used when a series has
                      no previous position, i.e. on the very first day)
    trust_overdue:    False (default): an order past its expected date that
                      hasn't arrived is NOT counted as arriving soon, so the
                      lead-time guard can order a domestic "bridge" instead of
                      waiting on a late truck. True = the original behaviour.
    suppliers:        optional supplier settings to use instead of the
                      defaults the DQN was trained with (lead time and
                      reliability are DQN inputs; see policy.recommend)
    gap_rule:         bridge an empty shelf with a small domestic order when
                      the next delivery is further away than a domestic lead
                      time (see policy.recommend). Off by default; measured
                      with scripts/compare_guard.py.

    Returns three DataFrames, all for as_of_date d:
      positions        one row per series: stock movements and closing state
      open_orders      orders still open at the end of d (incl. new ones)
      recommendations  the policy decision per series, with its explanation
    """
    d = pd.Timestamp(as_of_date).date()
    window = network.guard_window_days

    keys = ["store_id", "item_id"]
    series = forecasts[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    fc = (forecasts.sort_values(keys + ["horizon_day"])
          .groupby(keys)["forecast_units"].apply(lambda s: s.to_numpy(dtype=float)))
    demand_map = demand.set_index(keys)["units"].to_dict()
    prev_map = (prev_positions.set_index(keys)["on_hand_end"].to_dict()
                if len(prev_positions) else {})
    seed_map = seed_daily_rate.set_index(keys)["avg_daily_units"].to_dict()

    orders = open_orders.copy()
    for col in ("order_date", "expected_arrival_date", "actual_arrival_date"):
        if col in orders:
            orders[col] = pd.to_datetime(orders[col]).dt.date
    orders_by_series = {k: g for k, g in orders.groupby(keys)} if len(orders) else {}

    positions, still_open, recs = [], [], []
    for store_id, item_id in series.itertuples(index=False):
        key = (store_id, item_id)
        seeded = key not in prev_map
        if seeded:
            rate = float(seed_map.get(key, 0.0) or 0.0)
            on_hand_start = int(math.ceil(INITIAL_COVERAGE_DAYS * rate))
        else:
            on_hand_start = int(prev_map[key])

        # 2. Receive deliveries due today (or earlier).
        mine = orders_by_series.get(key)
        received = 0
        open_rows = []
        if mine is not None:
            due = mine["actual_arrival_date"] <= d
            received = int(mine.loc[due, "quantity"].sum())
            open_rows = mine.loc[~due].to_dict("records")

        # 3. Sell what we can; the rest is lost.
        units = int(demand_map.get(key, 0) or 0)
        available = on_hand_start + received
        sold = min(available, units)
        lost = units - sold
        on_hand_end = available - sold

        # 5. Decide tomorrow's order with the trained policy.
        pipeline = float(sum(o["quantity"] for o in open_rows))
        # Orders EXPECTED to land inside the guard window (d+1 .. d+window).
        # An OVERDUE order (expected on or before today, still not here) is
        # late for a reason; unless told to trust it, don't count on it.
        overdue = float(sum(o["quantity"] for o in open_rows if o["expected_arrival_date"] <= d))
        arriving = float(sum(
            o["quantity"] for o in open_rows
            if o["expected_arrival_date"] <= d + timedelta(days=window)
            and (trust_overdue or o["expected_arrival_date"] > d)
        ))
        # Days until the next delivery we can count on (same trust rule as above).
        upcoming = [(o["expected_arrival_date"] - d).days for o in open_rows
                    if trust_overdue or o["expected_arrival_date"] > d]
        next_arrival = float(max(min(upcoming), 1)) if upcoming else None
        forecast_28d = fc[key]
        rec = recommend(network, on_hand_end, pipeline, forecast_28d, days_elapsed=0,
                        scenario=scenario, arriving_within_window=arriving,
                        max_cover_days=MAX_COVER_DAYS, suppliers=suppliers,
                        days_to_next_arrival=next_arrival, gap_rule=gap_rule)

        # 6. Place the order (the simulation auto-approves the recommendation).
        if rec.order_units > 0:
            order_day = d + timedelta(days=1)
            expected_lead, actual_lead = sample_lead_time(rec.supplier, scenario, store_id,
                                                          item_id, order_day, suppliers)
            open_rows.append({
                "order_id": f"{order_day.isoformat()}-{store_id}-{item_id}",
                "store_id": store_id, "item_id": item_id, "supplier": rec.supplier,
                "quantity": int(rec.order_units), "order_date": order_day,
                "expected_arrival_date": order_day + timedelta(days=expected_lead),
                "actual_arrival_date": order_day + timedelta(days=actual_lead),
            })

        on_order = int(sum(o["quantity"] for o in open_rows))
        avg_fc = float(np.mean(forecast_28d)) if len(forecast_28d) else 0.0
        positions.append({
            "as_of_date": d, "store_id": store_id, "item_id": item_id,
            "on_hand_start": on_hand_start, "received_units": received,
            "demand_units": units, "sold_units": sold, "lost_sales_units": lost,
            "on_hand_end": on_hand_end, "on_order_units": on_order,
            "inventory_position": on_hand_end + on_order,
            "avg_daily_forecast": round(avg_fc, 4),
            "days_of_cover": round(on_hand_end / avg_fc, 2) if avg_fc > 0 else None,
            "overdue_units": int(overdue),
            "is_stockout": lost > 0, "is_seeded": seeded,
        })
        for o in open_rows:
            still_open.append({**o, "as_of_date": d})
        recs.append({
            "as_of_date": d, "store_id": store_id, "item_id": item_id,
            "action_id": rec.action_id, "action": rec.action, "supplier": rec.supplier,
            "order_units": int(rec.order_units), "network_action": rec.network_action,
            "guard_changed": rec.guard_changed, "overstock_rule": rec.overstock_rule,
            "guard_reasons": "; ".join(rec.guard_reasons),
            "baseline_action": rec.baseline_action, "baseline_units": int(rec.baseline_units),
            "on_hand": on_hand_end, "on_order": int(pipeline),
            "q_values": ",".join(f"{v:.4f}" for v in rec.q_values),
            "scenario": scenario, "model_version": network.version,
        })

    order_cols = ["as_of_date", "order_id", "store_id", "item_id", "supplier", "quantity",
                  "order_date", "expected_arrival_date", "actual_arrival_date"]
    return {
        "positions": pd.DataFrame(positions),
        "open_orders": pd.DataFrame(still_open, columns=order_cols),
        "recommendations": pd.DataFrame(recs),
    }
