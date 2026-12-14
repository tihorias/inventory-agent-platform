"""Rows the run-history listener writes for the dashboard's Pipeline runs page."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Repo layout (airflow/plugins) on a laptop or in CI; /opt/airflow/plugins inside the Airflow image.
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "airflow" / "plugins"), str(ROOT / "plugins")]

import run_history  # noqa: E402

T0 = datetime(2026, 12, 14, 0, 0, 5, tzinfo=timezone.utc)
NOW = T0 + timedelta(hours=1)


def test_run_row_flattens_enums_and_computes_duration():
    row = run_history.run_row({"dag_id": "daily_batch_pipeline", "run_id": "scheduled__x",
                               "run_type": "DagRunType.SCHEDULED", "state": "DagRunState.SUCCESS",
                               "start_date": T0, "end_date": T0 + timedelta(minutes=6, seconds=3),
                               "m5_date": "2016-03-15"}, NOW)
    assert row["state"] == "success" and row["run_type"] == "scheduled"
    assert row["duration_seconds"] == 363.0
    assert row["start_time"].startswith("2026-12-14T00:00:05") and row["m5_date"] == "2016-03-15"


def test_running_end_missing_gives_no_duration():
    row = run_history.run_row({"dag_id": "d", "run_id": "r", "state": "failed", "start_date": T0}, NOW)
    assert row["end_time"] is None and row["duration_seconds"] is None


def test_task_rows_keep_skipped_tasks_and_drop_never_started_without_fallback():
    tis = [
        {"task_id": "map_dates", "state": "success", "try_number": 1, "start_date": T0,
         "end_date": T0 + timedelta(seconds=4), "duration": 4.04},
        {"task_id": "publish_champion", "state": "skipped", "fallback_start": T0},
        {"task_id": "orphan", "state": "removed"},
    ]
    rows = run_history.task_rows("demand_model_training", "r1", tis, NOW)
    assert [r["task_id"] for r in rows] == ["map_dates", "publish_champion"]
    assert rows[0]["duration_seconds"] == 4.0 and rows[1]["state"] == "skipped"


def test_m5_date_comes_from_conf_or_asset_event():
    assert run_history.m5_date_from({"m5_date": "2016-03-20"}, []) == "2016-03-20"
    assert run_history.m5_date_from({}, [{"m5_date": "2016-03-15"}]) == "2016-03-15"
    assert run_history.m5_date_from(None, [{"dates": ["2016-03-12", "2016-03-14"]}]) == "2016-03-14"
    assert run_history.m5_date_from(None, [{}]) is None


def test_listener_is_off_when_disabled(monkeypatch):
    started = []
    monkeypatch.setenv("RUN_HISTORY_ENABLED", "false")
    monkeypatch.setattr(run_history.threading, "Thread", lambda **k: started.append(k))
    run = type("DR", (), {"dag_id": "daily_batch_pipeline", "run_id": "r"})()
    run_history.RunHistoryListener().on_dag_run_success(run, "")
    assert started == []


def test_listener_ignores_other_dags(monkeypatch):
    started = []

    class FakeThread:
        def __init__(self, **k):
            started.append(k)

        def start(self):
            pass

    monkeypatch.setenv("RUN_HISTORY_ENABLED", "true")
    monkeypatch.setattr(run_history.threading, "Thread", FakeThread)
    for dag_id in ("some_example_dag", "model_monitoring"):
        run_history.RunHistoryListener().on_dag_run_failed(type("DR", (), {"dag_id": dag_id, "run_id": "r"})(), "")
    assert [k["args"][0] for k in started] == ["model_monitoring"]


def test_m5_date_from_the_map_dates_xcom():
    assert run_history.m5_date_from_xcom({"m5_date": "2016-02-10", "partition": "20160210"}) == "2016-02-10"
    assert run_history.m5_date_from_xcom('{"m5_date": "2016-02-11"}') == "2016-02-11"
    assert run_history.m5_date_from_xcom(None) is None and run_history.m5_date_from_xcom("not json") is None
