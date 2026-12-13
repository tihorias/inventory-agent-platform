"""An in-memory stand-in for BigQuery, used by tests and offline agent evals.

It builds a tiny but CONSISTENT world - 2 stores x 3 items, 70 days of
synthetic sales - and runs the real forecaster and inventory simulation over
the last 14 days, so every tool returns the same kind of data it would in
production. No GCP credentials needed.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from inventory_ml import forecast
from inventory_ml.inventory import simulate_day
from inventory_ml.policy import QNetwork

from .data import records

STORES = ["CA_1", "CA_2"]
ITEMS = {"FOODS_3_090": 25.0, "FOODS_3_586": 9.0, "FOODS_1_218": 0.6}  # mean daily demand
START = date(2016, 1, 1)
DAYS = 70
SIM_DAYS = 14


class FakeInventoryData:
    def __init__(self, seed: int = 7):
        rng = np.random.default_rng(seed)
        dates = [START + timedelta(days=i) for i in range(DAYS)]
        rows = []
        for s in STORES:
            for item, rate in ITEMS.items():
                weekly = 1 + 0.3 * np.sin(np.arange(DAYS) * 2 * np.pi / 7)
                units = rng.poisson(rate * weekly)
                for d, u in zip(dates, units):
                    rows.append({"store_id": s, "item_id": item, "sale_date": d, "units": int(u),
                                 "sell_price": 2.5, "revenue": round(2.5 * int(u), 2),
                                 "is_event_day": d.day == 14, "is_snap_day": d.day <= 10,
                                 "event_name": "ValentinesDay" if (d.month, d.day) == (2, 14) else None,
                                 "temp_max_c": 18.0})
        self.sales = pd.DataFrame(rows)
        cal_dates = [START + timedelta(days=i) for i in range(DAYS + 40)]
        self.calendar = pd.DataFrame({"date": pd.to_datetime(cal_dates),
                                      "is_snap_day": [d.day <= 10 for d in cal_dates],
                                      "event_type": [None] * len(cal_dates)})
        self._simulate()

    # Run the real pipeline logic for the last SIM_DAYS days.
    def _simulate(self):
        network = QNetwork()
        history = self.sales.rename(columns={"sale_date": "date"})[["store_id", "item_id", "date", "units"]]
        prices = self.sales.groupby(["store_id", "item_id"], as_index=False)["sell_price"].last()
        prev = pd.DataFrame()
        orders = pd.DataFrame()
        self.positions, self.orders, self.recs, self.forecasts, self.selection = [], [], [], [], []
        for d in sorted(self.sales["sale_date"].unique())[-SIM_DAYS:]:
            fc, sel = forecast.forecast_all(history, prices, self.calendar, d)
            demand = self.sales[self.sales["sale_date"] == d][["store_id", "item_id", "units"]]
            seed = (self.sales[self.sales["sale_date"] <= d].groupby(["store_id", "item_id"])["units"]
                    .mean().rename("avg_daily_units").reset_index())
            out = simulate_day(d, demand, fc, prev, orders, seed, network)
            fc.insert(0, "as_of_date", d)
            sel.insert(0, "as_of_date", d)
            self.forecasts.append(fc)
            self.selection.append(sel)
            self.positions.append(out["positions"])
            self.orders.append(out["open_orders"])
            self.recs.append(out["recommendations"])
            prev = out["positions"][["store_id", "item_id", "on_hand_end"]]
            orders = out["open_orders"].drop(columns=["as_of_date"])
        cat = lambda frames: pd.concat(frames, ignore_index=True)
        self.positions, self.orders, self.recs = cat(self.positions), cat(self.orders), cat(self.recs)
        self.forecasts, self.selection = cat(self.forecasts), cat(self.selection)
        self.day = max(self.positions["as_of_date"])

    # --- the InventoryData interface ------------------------------------------
    def latest_dates(self) -> dict:
        return {"latest_sales_date": max(self.sales["sale_date"]).isoformat(),
                "latest_decision_date": self.day.isoformat(),
                "last_loaded_at": "2026-12-12T22:41:00+00:00"}

    def latest_decision_date(self):
        return self.day

    def search_items(self, text, store_id, limit):
        df = self.sales[self.sales["sale_date"] > self.day - timedelta(days=28)]
        if store_id:
            df = df[df["store_id"] == store_id]
        df = df[df["item_id"].str.contains(text.upper(), regex=False)]
        out = (df.groupby("item_id")["units"].mean().round(2).rename("avg_daily_units_28d")
               .reset_index().sort_values("avg_daily_units_28d", ascending=False).head(limit))
        out["dept_id"] = out["item_id"].str.rsplit("_", n=1).str[0]
        out["current_avg_price"] = 2.5
        return records(out)

    def stores(self):
        return [{"store_id": s, "state_id": "CA", "first_sale_date": START.isoformat(),
                 "last_sale_date": self.day.isoformat()} for s in STORES]

    def sales_history(self, store_id, item_id, days):
        df = self.sales[(self.sales["store_id"] == store_id) & (self.sales["item_id"] == item_id)
                        & (self.sales["sale_date"] > self.day - timedelta(days=days))]
        return records(df.drop(columns=["store_id", "item_id"]))

    def _one(self, df, store_id, item_id, day):
        return df[(df["as_of_date"] == day) & (df["store_id"] == store_id) & (df["item_id"] == item_id)]

    def inventory(self, store_id, item_id, day):
        pos = self._one(self.positions, store_id, item_id, day)
        orders = self._one(self.orders, store_id, item_id, day)[
            ["order_id", "supplier", "quantity", "order_date", "expected_arrival_date"]]
        return records(pos.drop(columns=["as_of_date"]).assign(as_of_date=day)), records(orders)

    def forecast(self, store_id, item_id, day):
        fc = self._one(self.forecasts, store_id, item_id, day)
        sel = self._one(self.selection, store_id, item_id, day)
        return (records(fc[["forecast_date", "horizon_day", "forecast_units", "method"]]),
                records(sel[["method", "wape_lightgbm", "wape_weekday_profile",
                             "wape_moving_average", "history_days"]]))

    def stored_recommendation(self, store_id, item_id, day):
        return records(self._one(self.recs, store_id, item_id, day))

    def alerts(self, day, store_id, limit):
        p = self.positions[self.positions["as_of_date"] == day]
        r = self.recs[self.recs["as_of_date"] == day]
        df = p.merge(r, on=["as_of_date", "store_id", "item_id"])
        if store_id:
            df = df[df["store_id"] == store_id]
        df = df.sort_values(["is_stockout", "days_of_cover"], ascending=[False, True]).head(limit)
        return records(df[["store_id", "item_id", "on_hand_end", "on_order_units", "days_of_cover",
                           "lost_sales_units", "is_stockout", "action", "order_units", "supplier",
                           "guard_changed", "guard_reasons"]])

    def decision_summary(self, day, store_id):
        r = self.recs[self.recs["as_of_date"] == day]
        if store_id:
            r = r[r["store_id"] == store_id]
        out = (r.groupby(["store_id", "action"])
               .agg(items=("item_id", "count"), units=("order_units", "sum"),
                    guard_overrides=("guard_changed", "sum")).reset_index())
        return records(out)

    def store_kpis(self, store_id, days):
        s = self.sales[self.sales["sale_date"] > self.day - timedelta(days=days)]
        if store_id:
            s = s[s["store_id"] == store_id]
        agg = s.groupby(["sale_date", "store_id"]).agg(total_units=("units", "sum"),
                                                        total_revenue=("revenue", "sum")).reset_index()
        p = self.positions.groupby(["as_of_date", "store_id"]).agg(
            sold=("sold_units", "sum"), demand=("demand_units", "sum"),
            lost_sales_units=("lost_sales_units", "sum"), stockout_items=("is_stockout", "sum")).reset_index()
        p["fill_rate"] = (p["sold"] / p["demand"].clip(lower=1)).round(4)
        agg = agg.merge(p.rename(columns={"as_of_date": "sale_date"})[
            ["sale_date", "store_id", "fill_rate", "lost_sales_units", "stockout_items"]],
            on=["sale_date", "store_id"], how="left")
        return records(agg)

    def data_quality(self, day):
        return [{"check_name": n, "table_name": "fct_daily_sales", "status": "PASS",
                 "failed_rows": 0, "details": None}
                for n in ("partition_not_empty", "unique_key", "not_null_units", "revenue_consistent")]

    def latest_briefing(self):
        return []
