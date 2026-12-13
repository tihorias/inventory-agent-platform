"""Inventory simulation: stock flows, idempotency and order placement."""
from datetime import date

import pandas as pd
import pytest

from inventory_ml.inventory import sample_lead_time, simulate_day
from inventory_ml.policy import QNetwork

D = date(2016, 3, 1)


@pytest.fixture(scope="module")
def network():
    return QNetwork()


def _forecasts(rate, series=(("CA_1", "FOODS_3_001"),)):
    return pd.DataFrame([{"store_id": s, "item_id": i, "horizon_day": h, "forecast_units": rate}
                         for s, i in series for h in range(1, 29)])


def _empty_orders():
    return pd.DataFrame(columns=["order_id", "store_id", "item_id", "supplier", "quantity",
                                 "order_date", "expected_arrival_date", "actual_arrival_date"])


def test_first_day_seeds_seven_days_of_cover(network):
    out = simulate_day(D, pd.DataFrame([{"store_id": "CA_1", "item_id": "FOODS_3_001", "units": 4}]),
                       _forecasts(5.0), pd.DataFrame(), _empty_orders(),
                       pd.DataFrame([{"store_id": "CA_1", "item_id": "FOODS_3_001", "avg_daily_units": 5.0}]),
                       network)
    pos = out["positions"].iloc[0]
    assert pos["is_seeded"] and pos["on_hand_start"] == 35
    assert pos["sold_units"] == 4 and pos["on_hand_end"] == 31


def test_receives_due_orders_and_records_lost_sales(network):
    prev = pd.DataFrame([{"store_id": "CA_1", "item_id": "FOODS_3_001", "on_hand_end": 2}])
    orders = pd.DataFrame([
        {"order_id": "a", "store_id": "CA_1", "item_id": "FOODS_3_001", "supplier": "domestic",
         "quantity": 3, "order_date": date(2016, 2, 27), "expected_arrival_date": date(2016, 3, 1),
         "actual_arrival_date": date(2016, 3, 1)},
        {"order_id": "b", "store_id": "CA_1", "item_id": "FOODS_3_001", "supplier": "offshore",
         "quantity": 50, "order_date": date(2016, 2, 20), "expected_arrival_date": date(2016, 3, 9),
         "actual_arrival_date": date(2016, 3, 12)},
    ])
    out = simulate_day(D, pd.DataFrame([{"store_id": "CA_1", "item_id": "FOODS_3_001", "units": 9}]),
                       _forecasts(6.0), prev, orders, pd.DataFrame(columns=["store_id", "item_id", "avg_daily_units"]),
                       network)
    pos = out["positions"].iloc[0]
    assert pos["received_units"] == 3          # order a arrived, b did not
    assert pos["sold_units"] == 5 and pos["lost_sales_units"] == 4
    assert pos["on_hand_end"] == 0 and pos["is_stockout"]
    ids = set(out["open_orders"]["order_id"])
    assert "a" not in ids and "b" in ids       # a was received, b still open
    # With 0 on hand the guard forces a domestic order for tomorrow.
    rec = out["recommendations"].iloc[0]
    assert rec["supplier"] == "domestic" and rec["order_units"] > 0
    assert f"2016-03-02-CA_1-FOODS_3_001" in ids


def test_same_inputs_same_outputs(network):
    args = (D, pd.DataFrame([{"store_id": "CA_1", "item_id": "FOODS_3_001", "units": 1}]),
            _forecasts(8.0), pd.DataFrame(), _empty_orders(),
            pd.DataFrame([{"store_id": "CA_1", "item_id": "FOODS_3_001", "avg_daily_units": 1.0}]),
            network)
    a, b = simulate_day(*args), simulate_day(*args)
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])


def test_lead_time_is_reproducible_and_plausible():
    first = sample_lead_time("offshore", "normal", "CA_1", "X", date(2016, 3, 2))
    assert first == sample_lead_time("offshore", "normal", "CA_1", "X", date(2016, 3, 2))
    expected, actual = first
    assert expected == 18 and actual >= 1
