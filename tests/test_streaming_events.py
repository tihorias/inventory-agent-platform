"""POS event generation: exact totals (for reconciliation), determinism, dedupe."""
from datetime import date

import pandas as pd

from streaming.events import day_events, split_units, with_duplicates

DAY = date(2016, 3, 15)
SALES = pd.DataFrame({"store_id": ["CA_1", "CA_1", "CA_2"], "item_id": ["A", "B", "A"], "units": [17, 0, 5]})


def test_split_units_sums_exactly():
    import numpy as np

    rng = np.random.default_rng(0)
    for total in (0, 1, 2, 7, 40):
        parts = split_units(total, rng)
        assert sum(parts) == total and all(1 <= p <= 3 for p in parts)


def test_events_reconcile_to_daily_totals_and_stay_in_store_hours():
    ev = day_events(SALES, DAY, {("CA_1", "A"): 2.5})
    totals = ev.groupby(["store_id", "item_id"])["units"].sum().to_dict()
    assert totals == {("CA_1", "A"): 17, ("CA_2", "A"): 5}
    hours = pd.to_datetime(ev["event_ts"]).dt.hour
    assert hours.min() >= 8 and hours.max() < 22
    assert ev["event_ts"].is_monotonic_increasing
    assert ev["event_id"].is_unique


def test_same_day_same_events():
    pd.testing.assert_frame_equal(day_events(SALES, DAY), day_events(SALES, DAY))


def test_duplicates_share_ids_and_dedupe_restores_totals():
    ev = day_events(SALES, DAY)
    dup = with_duplicates(ev, rate=0.5)
    assert len(dup) > len(ev) and dup["event_id"].nunique() == len(ev)
    deduped = dup.drop_duplicates("event_id")       # what the BigQuery view does
    assert deduped["units"].sum() == SALES["units"].sum()
