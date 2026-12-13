"""Offline policy experiments: replay the same days under different rules.

Changing a decision rule (like how overdue orders are treated) should be
MEASURED, not argued about. This replays a range of real days through the
inventory simulation once per variant, with everything else identical:

  * the same actual demand (M5 sales) and the same forecasts
  * the same starting stock (seeded at 7 days of cover)
  * the same random supplier delays (lead times are seeded from store, item
    and order date, so the same order gets the same delay in every variant)

So any difference in fill rate, lost sales or stock is caused by the rule.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from .inventory import simulate_day
from .policy import QNetwork


def replay(days: list[date], demand: dict, forecasts: dict, seed: pd.DataFrame,
           network: QNetwork, **sim_kwargs) -> pd.DataFrame:
    """Run simulate_day over `days` in order; return all daily positions.

    demand[d]    -> store_id, item_id, units
    forecasts[d] -> store_id, item_id, horizon_day, forecast_units
    """
    prev, orders, frames = pd.DataFrame(), pd.DataFrame(), []
    for d in days:
        out = simulate_day(d, demand[d], forecasts[d], prev, orders, seed, network, **sim_kwargs)
        frames.append(out["positions"].merge(
            out["recommendations"][["as_of_date", "store_id", "item_id", "order_units"]],
            on=["as_of_date", "store_id", "item_id"]))
        prev = out["positions"][["store_id", "item_id", "on_hand_end"]]
        orders = out["open_orders"].drop(columns=["as_of_date"])
    return pd.concat(frames, ignore_index=True)


def summarise(positions: pd.DataFrame, variant: str) -> dict:
    """Service level vs inventory cost, the trade-off every replenishment rule makes."""
    demand = positions["demand_units"].sum()
    return {
        "variant": variant,
        "days": positions["as_of_date"].nunique(),
        "fill_rate": round(float(positions["sold_units"].sum() / max(demand, 1)), 4),
        "lost_sales_units": int(positions["lost_sales_units"].sum()),
        "stockout_item_days": int(positions["is_stockout"].sum()),
        "orders_placed": int((positions["order_units"] > 0).sum()),
        "units_ordered": int(positions["order_units"].sum()),
        "avg_on_hand_units": round(float(positions["on_hand_end"].mean()), 2),
    }


def compare(days, demand, forecasts, seed, network, variants: dict[str, dict]) -> pd.DataFrame:
    """variants: name -> extra simulate_day kwargs, e.g. {"trust_overdue": True}."""
    rows = [summarise(replay(days, demand, forecasts, seed, network, **kw), name)
            for name, kw in variants.items()]
    return pd.DataFrame(rows)
