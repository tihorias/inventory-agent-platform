"""Policy A/B replays are deterministic and comparable."""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from inventory_ml.experiments import compare
from inventory_ml.policy import QNetwork

DAYS = [date(2016, 3, 1) + timedelta(days=i) for i in range(10)]
SERIES = [("CA_1", f"FOODS_3_{i:03d}") for i in range(6)]


def _inputs():
    rng = np.random.default_rng(3)
    demand, forecasts = {}, {}
    for d in DAYS:
        demand[d] = pd.DataFrame([{"store_id": s, "item_id": i, "units": int(rng.poisson(8))} for s, i in SERIES])
        forecasts[d] = pd.DataFrame([{"store_id": s, "item_id": i, "horizon_day": h, "forecast_units": 8.0}
                                     for s, i in SERIES for h in range(1, 29)])
    seed = pd.DataFrame([{"store_id": s, "item_id": i, "avg_daily_units": 8.0} for s, i in SERIES])
    return demand, forecasts, seed


def test_compare_is_deterministic_and_complete():
    demand, forecasts, seed = _inputs()
    variants = {"trust": {"trust_overdue": True}, "distrust": {"trust_overdue": False}}
    a = compare(DAYS, demand, forecasts, seed, QNetwork(), variants)
    b = compare(DAYS, demand, forecasts, seed, QNetwork(), variants)
    pd.testing.assert_frame_equal(a, b)
    assert list(a["variant"]) == ["trust", "distrust"]
    assert (a["days"] == 10).all() and a["fill_rate"].between(0, 1).all()


def test_gap_rule_is_a_comparable_variant():
    demand, forecasts, seed = _inputs()
    out = compare(DAYS, demand, forecasts, seed, QNetwork(), {
        "distrust": {"trust_overdue": False}, "gap": {"trust_overdue": False, "gap_rule": True}})
    a, b = out.set_index("variant").loc["distrust"], out.set_index("variant").loc["gap"]
    # Never fewer orders, and never a lower fill rate than without the rule.
    assert b["orders_placed"] >= a["orders_placed"] and b["fill_rate"] >= a["fill_rate"] - 1e-9
