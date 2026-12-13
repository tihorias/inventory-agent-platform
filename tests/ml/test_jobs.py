"""The Airflow ML steps end to end against an in-memory warehouse.

FakeWarehouse answers the handful of queries jobs.py makes and records the
partitions written, so the glue (dates, dtypes, contracts) is tested without
BigQuery. Two consecutive days are run to check that day 2 starts from
day 1's closing stock and open orders.
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from inventory_ml import jobs
from inventory_ml.warehouse import conform

DAYS = [date(2016, 3, 1) + timedelta(days=i) for i in range(2)]


class FakeWarehouse:
    def __init__(self):
        rng = np.random.default_rng(1)
        dates = pd.date_range("2016-01-01", "2016-03-02")
        rows = [{"store_id": s, "item_id": i, "sale_date": d.date(), "units": int(rng.poisson(r)),
                 "sell_price": 3.0}
                for s in ("CA_1", "CA_2") for i, r in (("FOODS_3_001", 12), ("FOODS_3_002", 2))
                for d in dates]
        self.fct = pd.DataFrame(rows)
        cal = pd.date_range("2015-12-01", "2016-04-30")
        self.dim_date = pd.DataFrame({"date": cal.date, "is_snap_day": cal.day <= 10, "event_type": None})
        self.written = {}

    def table(self, layer, name):
        return f"{layer}.{name}"

    def _stored(self, name, day):
        df = self.written.get((name, day))
        return df.copy() if df is not None else None

    def query(self, sql, **p):
        f = self.fct
        if "ARRAY_AGG(sell_price" in sql:
            sub = f[(f.sale_date >= p["start"]) & (f.sale_date <= p["d"])]
            return sub.groupby(["store_id", "item_id"], as_index=False)["sell_price"].last()
        if "AVG(units)" in sql:
            sub = f[(f.sale_date >= p["start"]) & (f.sale_date <= p["d"])]
            return sub.groupby(["store_id", "item_id"])["units"].mean().rename("avg_daily_units").reset_index()
        if "sale_date AS date" in sql:
            sub = f[(f.sale_date >= p["start"]) & (f.sale_date <= p["d"])]
            return sub.rename(columns={"sale_date": "date"})[["store_id", "item_id", "date", "units"]]
        if "dim_date" in sql:
            return self.dim_date[(self.dim_date.date >= p["start"]) & (self.dim_date.date <= p["end"])]
        if "fct_daily_sales" in sql and "sale_date = @d" in sql:
            return f[f.sale_date == p["d"]][["store_id", "item_id", "units"]]
        for name in ("demand_forecast", "inventory_position", "open_orders"):
            if name in sql:
                day = p.get("d") or p.get("p")
                stored = self._stored(name, day)
                if stored is None:
                    cols = {"inventory_position": ["store_id", "item_id", "on_hand_end"],
                            "open_orders": ["order_id", "store_id", "item_id", "supplier", "quantity",
                                            "order_date", "expected_arrival_date", "actual_arrival_date"],
                            "demand_forecast": ["store_id", "item_id", "horizon_day", "forecast_units"]}[name]
                    return pd.DataFrame(columns=cols)
                return stored
        raise AssertionError(f"unexpected query: {sql}")

    def write_partition(self, df, layer, table, day):
        rows = conform(df, table)  # the real contract check
        self.written[(table, day)] = rows
        return len(rows)


@pytest.fixture
def wh(monkeypatch):
    fake = FakeWarehouse()
    monkeypatch.setattr(jobs, "_wh", lambda cfg: fake)
    return fake


def test_two_days_forecast_then_replenish(wh):
    cfg = {"project": "p"}
    fc = jobs.run_forecasts([d.isoformat() for d in DAYS], cfg)
    assert [s["rows"] for s in fc] == [4 * 28, 4 * 28]
    sim = jobs.run_replenishment(DAYS, cfg)
    assert sim[0]["seeded"] and not sim[1]["seeded"]

    day1 = wh.written[("inventory_position", DAYS[0])]
    day2 = wh.written[("inventory_position", DAYS[1])]
    merged = day1.merge(day2, on=["store_id", "item_id"], suffixes=("_1", "_2"))
    # Day 2 opens with day 1's closing stock.
    assert (merged["on_hand_start_2"] == merged["on_hand_end_1"]).all()
    # Every row satisfies the stock-flow identity.
    for d in (day1, day2):
        assert ((d.on_hand_start + d.received_units - d.sold_units) == d.on_hand_end).all()
        assert ((d.sold_units + d.lost_sales_units) == d.demand_units).all()
    recs = wh.written[("reorder_recommendations", DAYS[0])]
    assert set(recs.columns) >= {"action", "order_units", "model_version", "_created_at"}


def test_missing_gold_day_is_a_clear_error(wh):
    with pytest.raises(RuntimeError, match="No gold sales"):
        jobs.run_forecasts(["2016-03-05"], {"project": "p"})


def test_conform_rejects_nulls_in_required_columns():
    df = pd.DataFrame([{"as_of_date": None, "store_id": "CA_1", "item_id": "X", "method": "lightgbm",
                        "wape_lightgbm": None, "wape_weekday_profile": None, "wape_moving_average": None,
                        "history_days": 10}])
    with pytest.raises(ValueError, match="NULLs in REQUIRED column as_of_date"):
        conform(df, "forecast_selection")
