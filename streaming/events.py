"""Turn one day of M5 sales into individual point-of-sale events.

M5 only has DAILY totals per store and item. The simulator splits each total
into realistic transactions (1-3 units each) spread over store opening
hours, so the stream looks like a till feed:

    {"event_id": "...", "event_ts": "2016-03-15T14:03:27", "store_id": "CA_1",
     "item_id": "FOODS_3_090", "units": 2, "unit_price": 1.48}

Reproducible: the same day always produces the same events (seeded RNG), so
a replay after a crash publishes identical event_ids and the BigQuery-side
de-duplication collapses them.
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

OPEN_HOUR, CLOSE_HOUR = 8, 22


def split_units(total: int, rng: np.random.Generator) -> list[int]:
    """Split a daily total into baskets of 1-3 units (sums back exactly)."""
    parts, left = [], int(total)
    while left > 0:
        take = int(min(left, rng.choice([1, 1, 1, 2, 2, 3])))
        parts.append(take)
        left -= take
    return parts


def day_events(day_sales: pd.DataFrame, day: date, prices: dict | None = None,
               seed: int = 7) -> pd.DataFrame:
    """day_sales: store_id, item_id, units (one row per store-item for `day`).

    Returns events sorted by event time. Units sum to the daily totals
    exactly, which is what makes batch-vs-stream reconciliation possible.
    """
    rng = np.random.default_rng([seed, day.toordinal()])
    opening = datetime.combine(day, datetime.min.time()) + timedelta(hours=OPEN_HOUR)
    span = (CLOSE_HOUR - OPEN_HOUR) * 3600
    rows = []
    for r in day_sales.itertuples(index=False):
        for i, units in enumerate(split_units(r.units, rng)):
            ts = opening + timedelta(seconds=int(rng.integers(0, span)))
            key = f"{day.isoformat()}|{r.store_id}|{r.item_id}|{i}"
            rows.append({
                "event_id": hashlib.sha1(key.encode()).hexdigest()[:20],
                "event_ts": ts.isoformat(timespec="seconds"),
                "store_id": r.store_id, "item_id": r.item_id, "units": int(units),
                "unit_price": float((prices or {}).get((r.store_id, r.item_id), 0.0) or 0.0),
            })
    events = pd.DataFrame(rows, columns=["event_id", "event_ts", "store_id", "item_id", "units", "unit_price"])
    return events.sort_values("event_ts", kind="stable").reset_index(drop=True)


def with_duplicates(events: pd.DataFrame, rate: float, seed: int = 11) -> pd.DataFrame:
    """Re-send a fraction of events with the SAME event_id, the way at-least-
    once delivery or a client retry would. Downstream must count them once."""
    if rate <= 0 or events.empty:
        return events
    dup = events.sample(frac=rate, random_state=seed)
    return pd.concat([events, dup]).sort_values("event_ts", kind="stable").reset_index(drop=True)
