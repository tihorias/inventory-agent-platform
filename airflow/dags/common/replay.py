"""Decides which historical M5 day a daily run processes.

WHY A REPLAY?
The M5 dataset is historical (2011-01-29 to 2016-05-22). To make the
pipeline behave like a live system, each daily Airflow run "receives" one
M5 day, as if the stores had just sent yesterday's sales.

NEXT-DAY CURSOR (Day 4)
Each run takes the day after the latest day already in gold:

    gold ends 2016-03-14  ->  this run processes 2016-03-15
    (laptop off for 3 days, no runs)
    gold still ends 2016-03-15  ->  the next run processes 2016-03-16

So days when Airflow isn't running are simply not processed: no gaps, no
catch-up. (Days 1-3 mapped the calendar date to an M5 date instead, which
left holes whenever the laptop was off.)

Re-runs stay safe: the first time a run starts, its day is written to
ops.replay_log. Clearing and re-running that run later reads the same day
back instead of taking the next one.

This module has NO Airflow or BigQuery imports on purpose, so the rules can
be unit-tested with plain pytest in milliseconds; the DAG does the I/O.
"""

from __future__ import annotations

from datetime import date, timedelta

# Where the replay starts if gold is empty (a brand-new environment).
FIRST_REPLAY_DATE = date(2016, 1, 1)

# First and last days that have sales in sales_train_evaluation.csv
# (d_1 .. d_1941).
M5_FIRST_DATE = date(2011, 1, 29)
M5_LAST_DATE = date(2016, 5, 22)


def in_dataset(d: date) -> bool:
    return M5_FIRST_DATE <= d <= M5_LAST_DATE


def choose_m5_date(latest_gold: date | None, previous: date | None = None,
                   override: date | None = None) -> tuple[date | None, str]:
    """Pick this run's M5 day. Returns (day or None, how it was chosen).

    override   - an explicit day passed when triggering by hand ({"m5_date": ...})
    previous   - the day this same run was given before (a cleared re-run)
    latest_gold- the newest sale_date in gold.fct_daily_sales

    None means "nothing left to replay": the caller skips the run.
    """
    if override is not None:
        if not in_dataset(override):
            raise ValueError(f"{override} is outside the M5 data ({M5_FIRST_DATE}..{M5_LAST_DATE})")
        return override, "override"
    if previous is not None:
        return previous, "reused"
    nxt = FIRST_REPLAY_DATE if latest_gold is None else latest_gold + timedelta(days=1)
    return (nxt, "next_day") if in_dataset(nxt) else (None, "end_of_data")
