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

# Same 4 stores as the real M5 slice: the agent's system prompt says CA_1..CA_4,
# so a smaller fake world made correct answers look like hallucinations to the
# eval judge (which only sees tool outputs). CA_1/CA_2 come first, so their
# random data is unchanged.
STORES = ["CA_1", "CA_2", "CA_3", "CA_4"]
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
        o = self.orders[self.orders["as_of_date"] == day]
        nxt = (o.groupby(["store_id", "item_id"])["expected_arrival_date"].min()
               .rename("next_expected_arrival").reset_index())
        df = p.merge(r, on=["as_of_date", "store_id", "item_id"]).merge(nxt, on=["store_id", "item_id"], how="left")
        if store_id:
            df = df[df["store_id"] == store_id]
        df = df.sort_values(["is_stockout", "days_of_cover"], ascending=[False, True]).head(limit)
        return records(df[["store_id", "item_id", "on_hand_end", "on_order_units", "overdue_units", "days_of_cover",
                           "lost_sales_units", "is_stockout", "action", "order_units", "supplier",
                           "network_action", "guard_changed", "overstock_rule", "guard_reasons",
                           "next_expected_arrival"]])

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

    def pipeline_runs(self, days, dag_id):
        # A week of daily runs; one failed quality gate that was fixed and re-run.
        rows = []
        for i in range(min(days, 7)):
            d = self.day - timedelta(days=i)
            start = f"2026-12-{14 - i:02d}T00:00:05+00:00"
            rows.append({"dag_id": "daily_batch_pipeline", "run_id": f"scheduled__2026-12-{14 - i:02d}",
                         "run_type": "scheduled", "state": "failed" if i == 2 else "success",
                         "m5_date": d.isoformat(), "start_time": start, "end_time": None,
                         "duration_seconds": 377.0 if i != 2 else 241.0,
                         "failed_tasks": "spark_quality_gate" if i == 2 else None})
            rows.append({"dag_id": "inventory_agent_pipeline", "run_id": f"asset_triggered__{14 - i}",
                         "run_type": "asset_triggered", "state": "success", "m5_date": d.isoformat(),
                         "start_time": start, "end_time": None, "duration_seconds": 412.0, "failed_tasks": None})
        rows.append({"dag_id": "daily_batch_pipeline", "run_id": "manual__rerun",
                     "run_type": "manual", "state": "success",
                     "m5_date": (self.day - timedelta(days=2)).isoformat(),
                     "start_time": "2026-12-12T15:10:00+00:00", "end_time": None,
                     "duration_seconds": 362.0, "failed_tasks": None})
        return [r for r in rows if not dag_id or r["dag_id"] == dag_id]

    # --- Day 3 ------------------------------------------------------------------
    def model_evaluations(self, limit=4):
        return [
            {"evaluated_at": "2026-12-14T06:10:00+00:00", "version": "v2", "role": "challenger",
             "holdout_cutoff": "2016-02-15", "wape": 0.512, "bias": -0.031, "wape_week1": 0.47,
             "promoted": True, "decision_reason": "WAPE 0.5120 vs champion 0.6630 (needed <= 0.6564)"},
            {"evaluated_at": "2026-12-14T06:10:00+00:00", "version": "v1", "role": "champion",
             "holdout_cutoff": "2016-02-15", "wape": 0.663, "bias": 0.118, "wape_week1": 0.61,
             "promoted": False, "decision_reason": "WAPE 0.5120 vs champion 0.6630 (needed <= 0.6564)"},
        ][:limit]

    def drift(self):
        return [
            {"as_of_date": self.day.isoformat(), "metric": "forecast_wape_ratio_7d", "value": 1.04,
             "status": "OK", "details": "live 1-7d WAPE 0.4888 vs holdout 0.4700 over 7 days", "model_version": "v2"},
            {"as_of_date": self.day.isoformat(), "metric": "psi_units", "value": 0.03, "status": "OK",
             "details": "last 7 days vs training data (v2)", "model_version": "v2"},
            {"as_of_date": self.day.isoformat(), "metric": "psi_sell_price", "value": 0.12, "status": "WARN",
             "details": "last 7 days vs training data (v2)", "model_version": "v2"},
        ]

    def accuracy_trend(self, days=14):
        return [{"as_of_date": (self.day - timedelta(days=i)).isoformat(), "wape_1_7d": round(0.47 + 0.01 * (i % 3), 4),
                 "model_version": "lgbm_demand_v2"} for i in range(min(days, 7))]

    def live_sales(self, store_id, item_id, limit):
        from streaming.events import day_events

        live_day = self.day + timedelta(days=1)
        base = self.sales[self.sales["sale_date"] == self.day][["store_id", "item_id", "units"]]
        ev = day_events(base, live_day, {})
        ev = ev[ev["event_ts"] < f"{live_day.isoformat()}T15:00:00"]  # "now" = 3 pm
        ev["revenue"] = ev["units"] * 2.5
        if store_id:
            ev = ev[ev["store_id"] == store_id]
        if item_id:
            ev = ev[ev["item_id"] == item_id]
        stores = (ev.groupby("store_id").agg(units=("units", "sum"), transactions=("event_id", "count"),
                                             revenue=("revenue", "sum"), last_sale_local=("event_ts", "max"))
                  .reset_index())
        items = (ev.groupby(["store_id", "item_id"]).agg(units=("units", "sum"), transactions=("event_id", "count"),
                                                         revenue=("revenue", "sum"), last_sale_local=("event_ts", "max"))
                 .reset_index().sort_values("units", ascending=False).head(limit))
        return {"sale_date": live_day.isoformat(), "stores": records(stores), "items": records(items)}

