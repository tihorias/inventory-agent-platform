"""Unit tests for the replay date mapping.

These test pure Python (no Airflow, no GCP), so they run in milliseconds,
both locally and in CI:  pytest tests/test_replay.py
"""

import sys
from datetime import date
from pathlib import Path

# Make airflow/dags importable so we can `import common.replay`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "airflow" / "dags"))
# Inside the Airflow container the dags folder lives here instead.
sys.path.insert(0, "/opt/airflow/dags")

from common.replay import (  # noqa: E402
    ANCHOR_M5_DATE,
    ANCHOR_RUN_DATE,
    M5_LAST_DATE,
    last_replayable_run_date,
    m5_date_for_run,
)


def test_anchor_maps_to_anchor():
    assert m5_date_for_run(ANCHOR_RUN_DATE) == ANCHOR_M5_DATE


def test_one_day_later_is_one_m5_day_later():
    assert m5_date_for_run(date(2026, 10, 2)) == date(2016, 1, 2)


def test_leap_day_is_handled():
    # 2016 is a leap year: Feb 29 must exist in the replay.
    assert m5_date_for_run(date(2026, 11, 29)) == date(2016, 2, 29)


def test_dates_after_dataset_end_return_none():
    assert m5_date_for_run(last_replayable_run_date()) == M5_LAST_DATE
    assert m5_date_for_run(date(2030, 1, 1)) is None


def test_dates_before_dataset_start_return_none():
    assert m5_date_for_run(date(2000, 1, 1)) is None
