"""The replay cursor: each daily run processes the day after gold's latest day."""
import sys
from datetime import date
from pathlib import Path

import pytest

# Repo layout (airflow/dags) on a laptop or in CI; /opt/airflow/dags inside the Airflow image.
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "airflow" / "dags"), str(ROOT / "dags")]

from common.replay import (  # noqa: E402
    FIRST_REPLAY_DATE,
    M5_LAST_DATE,
    choose_m5_date,
)


def test_takes_the_day_after_gold():
    assert choose_m5_date(date(2016, 3, 14)) == (date(2016, 3, 15), "next_day")


def test_days_off_leave_no_gap():
    # Laptop off for a week: the cursor didn't move, so the next run simply
    # continues from where gold ends.
    assert choose_m5_date(date(2016, 3, 15))[0] == date(2016, 3, 16)


def test_crosses_month_and_leap_day():
    assert choose_m5_date(date(2016, 2, 28))[0] == date(2016, 2, 29)
    assert choose_m5_date(date(2016, 2, 29))[0] == date(2016, 3, 1)


def test_rerun_reuses_its_day():
    # Gold already contains the run's own day after its first attempt; the
    # re-run must not move on to the next day.
    assert choose_m5_date(date(2016, 3, 15), previous=date(2016, 3, 15)) == (date(2016, 3, 15), "reused")


def test_override_wins_and_is_validated():
    assert choose_m5_date(date(2016, 3, 15), override=date(2016, 1, 5)) == (date(2016, 1, 5), "override")
    with pytest.raises(ValueError):
        choose_m5_date(None, override=date(2020, 1, 1))


def test_empty_gold_starts_at_the_first_replay_day():
    assert choose_m5_date(None) == (FIRST_REPLAY_DATE, "next_day")


def test_end_of_data_skips():
    assert choose_m5_date(M5_LAST_DATE) == (None, "end_of_data")
