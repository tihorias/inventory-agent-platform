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
    assert "2016-03-02-CA_1-FOODS_3_001" in ids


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


def _late_order():
    return pd.DataFrame([{
        "order_id": "late", "store_id": "CA_1", "item_id": "FOODS_3_001", "supplier": "offshore",
        "quantity": 100, "order_date": date(2016, 2, 10), "expected_arrival_date": date(2016, 2, 28),
        "actual_arrival_date": date(2016, 3, 6)}])


@pytest.mark.parametrize("trust", [True, False])
def test_overdue_orders_only_count_when_trusted(network, trust):
    prev = pd.DataFrame([{"store_id": "CA_1", "item_id": "FOODS_3_001", "on_hand_end": 12}])
    out = simulate_day(D, pd.DataFrame([{"store_id": "CA_1", "item_id": "FOODS_3_001", "units": 10}]),
                       _forecasts(10.0), prev, _late_order(),
                       pd.DataFrame(columns=["store_id", "item_id", "avg_daily_units"]), network,
                       trust_overdue=trust)
    pos, rec = out["positions"].iloc[0], out["recommendations"].iloc[0]
    assert pos["overdue_units"] == 100          # Feb 28 has passed, truck not here
    if trust:
        # The late truck counts as "arriving soon": the guard doesn't force an order.
        assert "stock may run out" not in rec["guard_reasons"]
    else:
        # Not trusted: 2 units vs ~70 needed in 5 days -> domestic bridge order.
        assert "stock may run out" in rec["guard_reasons"]
        assert rec["supplier"] == "domestic" and rec["order_units"] > 0


def test_supplier_overrides_change_the_state(network):
    from dataclasses import replace

    from inventory_ml.policy import recommend
    from inventory_ml.simulator import SUPPLIERS

    slow = {k: replace(v) for k, v in SUPPLIERS.items()}
    slow["domestic"] = replace(SUPPLIERS["domestic"], lead_time_mean=9.0, reliability=0.7)
    base = recommend(network, 40, 0, [8.0] * 28)
    changed = recommend(network, 40, 0, [8.0] * 28, suppliers=slow)
    assert base.state != changed.state            # lead time + reliability are DQN inputs
    assert changed.guard_detail["window"] == 11   # guard window = domestic lead + buffer
