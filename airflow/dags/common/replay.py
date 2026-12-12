"""Maps a real Airflow run date to a historical M5 date.

WHY A REPLAY?
The M5 dataset is historical (2011-01-29 to 2016-05-22). To make the
pipeline behave like a live system, each daily Airflow run "receives" one
M5 day, as if the stores had just sent yesterday's sales:

    Airflow run date 2026-10-01  ->  M5 date 2016-01-01
    Airflow run date 2026-10-02  ->  M5 date 2016-01-02
    ...

This gives us real pipeline behaviour for free: incremental daily loads,
safe re-runs, and backfills over a date range.

This module has NO Airflow imports on purpose, so it can be unit-tested
with plain pytest in milliseconds.
"""

from __future__ import annotations

from datetime import date, timedelta

# The anchor pair that defines the mapping. Change these two dates to replay
# a different period of M5.
ANCHOR_RUN_DATE = date(2026, 10, 1)
ANCHOR_M5_DATE = date(2016, 1, 1)

# First and last days that have sales in sales_train_evaluation.csv
# (d_1 .. d_1941).
M5_FIRST_DATE = date(2011, 1, 29)
M5_LAST_DATE = date(2016, 5, 22)


def m5_date_for_run(run_date: date) -> date | None:
    """Return the M5 business date for an Airflow run date.

    Returns None when the mapped date falls outside the dataset, so the
    caller can skip the run cleanly instead of failing.
    """
    offset_days = (run_date - ANCHOR_RUN_DATE).days
    m5_date = ANCHOR_M5_DATE + timedelta(days=offset_days)
    if M5_FIRST_DATE <= m5_date <= M5_LAST_DATE:
        return m5_date
    return None


def last_replayable_run_date() -> date:
    """The final Airflow date that still has M5 data (useful for docs/tests)."""
    return ANCHOR_RUN_DATE + (M5_LAST_DATE - ANCHOR_M5_DATE)
