"""Copies Airflow's run history to BigQuery, for the dashboard's "Pipeline runs" page.

Why: the Airflow UI and its database live on a laptop. The dashboard is
online all the time, so it needs its own copy of what ran, when, how long it
took and whether it worked:

    ops.pipeline_runs   one row per finished DAG run
    ops.task_runs       one row per task in that run

How: an Airflow *listener* (a plugin hook) fires whenever a DAG run finishes,
success or failure. It reads that run's task instances from Airflow's own
database and appends them to BigQuery in a background thread, so the
scheduler never waits on the network. A cleared and re-run DAG run simply
appends newer rows; the dashboard keeps the latest row per run.

One-off import of everything that ran before this plugin existed:

    make runs-import     (= python /opt/airflow/plugins/run_history.py --import-all)

Set RUN_HISTORY_ENABLED=false to turn the listener off (tests do).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone

from airflow.listeners import hookimpl
from airflow.plugins_manager import AirflowPlugin

log = logging.getLogger(__name__)

# Only the project's DAGs are recorded.
TRACKED_DAGS = {"daily_batch_pipeline", "inventory_agent_pipeline", "model_monitoring",
                "demand_model_training", "history_backfill"}


def _enabled() -> bool:
    return os.environ.get("RUN_HISTORY_ENABLED", "true").lower() != "false"


def _iso(ts) -> str | None:
    return ts.astimezone(timezone.utc).isoformat() if ts else None


def _state(value) -> str:
    """Enum or string -> plain lowercase string ("DagRunState.SUCCESS" -> "success")."""
    text = getattr(value, "value", value)
    return str(text).split(".")[-1].lower() if text is not None else "none"


def run_row(dag_run: dict, recorded_at: datetime) -> dict:
    """One ops.pipeline_runs row from a plain dict of the run's fields."""
    start, end = dag_run["start_date"], dag_run.get("end_date")
    return {
        "dag_id": dag_run["dag_id"],
        "run_id": dag_run["run_id"],
        "run_type": _state(dag_run.get("run_type")),
        "state": _state(dag_run["state"]),
        "m5_date": dag_run.get("m5_date"),
        "start_time": _iso(start),
        "end_time": _iso(end),
        "duration_seconds": round((end - start).total_seconds(), 1) if start and end else None,
        "recorded_at": recorded_at.isoformat(),
    }


def task_rows(dag_id: str, run_id: str, tis: list[dict], recorded_at: datetime) -> list[dict]:
    """ops.task_runs rows. Tasks that never started (e.g. skipped before
    running) have no start time; they get the run's start so the partition
    column is always set."""
    out = []
    for ti in tis:
        start = ti.get("start_date") or ti.get("fallback_start")
        if start is None:
            continue
        end = ti.get("end_date")
        out.append({
            "dag_id": dag_id, "run_id": run_id, "task_id": ti["task_id"],
            "state": _state(ti.get("state")), "try_number": ti.get("try_number"),
            "start_time": _iso(start), "end_time": _iso(end),
            "duration_seconds": round(ti["duration"], 1) if ti.get("duration") is not None else None,
            "recorded_at": recorded_at.isoformat(),
        })
    return out


def m5_date_from(conf: dict | None, asset_extras: list[dict]) -> str | None:
    """The M5 day a run processed: from a manual {"m5_date": ...}, or from the
    Asset event that triggered it (the agent and monitoring DAGs)."""
    if conf and conf.get("m5_date"):
        return str(conf["m5_date"])
    for extra in asset_extras:
        if extra.get("m5_date"):
            return str(extra["m5_date"])
        if extra.get("dates"):
            return str(max(extra["dates"]))
    return None


# -----------------------------------------------------------------------------
# I/O: Airflow's database in, BigQuery out
# -----------------------------------------------------------------------------
def _bq():
    from google.cloud import bigquery

    project = os.environ["GCP_PROJECT_ID"]
    return bigquery.Client(project=project, location=os.environ.get("BQ_LOCATION", "US")), project


def _ops(project: str, table: str) -> str:
    return f"{project}.{os.environ.get('PIPELINE_ENV', 'dev')}_ops.{table}"


def _load(rows: list[dict], table: str, truncate: bool = False) -> None:
    if not rows:
        return
    from google.cloud import bigquery

    client, project = _bq()
    target = _ops(project, table)
    client.load_table_from_json(rows, target, job_config=bigquery.LoadJobConfig(
        schema=client.get_table(target).schema,
        write_disposition=(bigquery.WriteDisposition.WRITE_TRUNCATE if truncate
                           else bigquery.WriteDisposition.WRITE_APPEND))).result()


def _replay_day(run_id: str) -> str | None:
    """daily_batch_pipeline records its day in ops.replay_log (see common/replay.py)."""
    from google.cloud import bigquery

    client, project = _bq()
    rows = list(client.query(
        f"SELECT CAST(m5_date AS STRING) FROM `{_ops(project, 'replay_log')}` WHERE run_id = @r "
        "ORDER BY assigned_at DESC LIMIT 1",
        job_config=bigquery.QueryJobConfig(query_parameters=[
            bigquery.ScalarQueryParameter("r", "STRING", run_id)])).result())
    return rows[0][0] if rows else None


def m5_date_from_xcom(value) -> str | None:
    """map_dates returns {"m5_date": ..., ...}; Airflow stores it as JSON
    (sometimes as a JSON string inside the JSON column)."""
    import json

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return str(value["m5_date"]) if isinstance(value, dict) and value.get("m5_date") else None


def _xcom_day(session, dag_id: str, run_id: str) -> str | None:
    """The day a daily run processed, from its map_dates result. Works for
    runs from before the replay log existed (Days 1-3)."""
    try:
        from airflow.models.xcom import XComModel
        from sqlalchemy import select

        value = session.scalars(select(XComModel.value).where(
            XComModel.dag_id == dag_id, XComModel.run_id == run_id,
            XComModel.task_id == "map_dates", XComModel.key == "return_value")).first()
        return m5_date_from_xcom(value)
    except Exception:  # noqa: BLE001 - optional detail
        return None


def _collect(session, dag_id: str, run_id: str) -> tuple[dict, list[dict]]:
    """Read one finished run and its task instances as plain dicts."""
    from airflow.models.dagrun import DagRun
    from airflow.models.taskinstance import TaskInstance
    from sqlalchemy import select

    dr = session.scalars(select(DagRun).where(DagRun.dag_id == dag_id, DagRun.run_id == run_id)).one()
    extras = []
    try:
        extras = [dict(e.extra or {}) for e in dr.consumed_asset_events]
    except Exception:  # noqa: BLE001 - optional detail
        pass
    run = {"dag_id": dag_id, "run_id": run_id, "run_type": dr.run_type, "state": dr.state,
           "start_date": dr.start_date or dr.queued_at, "end_date": dr.end_date,
           "m5_date": m5_date_from(dr.conf, extras)}
    if not run["m5_date"] and dag_id == "daily_batch_pipeline":
        run["m5_date"] = _xcom_day(session, dag_id, run_id)
    tis = [{"task_id": ti.task_id, "state": ti.state, "try_number": ti.try_number,
            "start_date": ti.start_date, "end_date": ti.end_date, "duration": ti.duration,
            "fallback_start": run["start_date"]}
           for ti in session.scalars(select(TaskInstance).where(
               TaskInstance.dag_id == dag_id, TaskInstance.run_id == run_id)).all()]
    return run, tis


def record_run(dag_id: str, run_id: str) -> None:
    """Background thread: wait a moment for the scheduler to commit, then copy."""
    from airflow.utils.session import create_session

    try:
        time.sleep(3)
        with create_session() as session:
            run, tis = _collect(session, dag_id, run_id)
        if dag_id == "daily_batch_pipeline" and not run["m5_date"]:
            run["m5_date"] = _replay_day(run_id)
        now = datetime.now(timezone.utc)
        _load([run_row(run, now)], "pipeline_runs")
        _load(task_rows(dag_id, run_id, tis, now), "task_runs")
        log.info("Run history: recorded %s %s (%s)", dag_id, run_id, run["state"])
    except Exception:  # noqa: BLE001 - never break the scheduler over a history row
        log.exception("Run history: could not record %s %s", dag_id, run_id)


def import_all() -> None:
    """Replace the BigQuery history with every finished run in Airflow's database."""
    from airflow.models.dagrun import DagRun
    from airflow.utils.session import create_session
    from sqlalchemy import select

    now = datetime.now(timezone.utc)
    runs, tasks = [], []
    with create_session() as session:
        ids = session.execute(select(DagRun.dag_id, DagRun.run_id).where(
            DagRun.dag_id.in_(TRACKED_DAGS), DagRun.state.in_(["success", "failed"]))).all()
        for dag_id, run_id in ids:
            run, tis = _collect(session, dag_id, run_id)
            runs.append(run)
            tasks += task_rows(dag_id, run_id, tis, now)
    for run in runs:
        if run["dag_id"] == "daily_batch_pipeline" and not run["m5_date"]:
            run["m5_date"] = _replay_day(run["run_id"])
    _load([run_row(r, now) for r in runs if r["start_date"]], "pipeline_runs", truncate=True)
    _load(tasks, "task_runs", truncate=True)
    print(f"Imported {len(runs)} runs and {len(tasks)} task runs into BigQuery")


class RunHistoryListener:
    """Airflow calls these when a DAG run changes state (scheduler or API server)."""

    @hookimpl
    def on_dag_run_success(self, dag_run, msg):
        self._spawn(dag_run)

    @hookimpl
    def on_dag_run_failed(self, dag_run, msg):
        self._spawn(dag_run)

    @staticmethod
    def _spawn(dag_run):
        if _enabled() and dag_run.dag_id in TRACKED_DAGS:
            threading.Thread(target=record_run, args=(dag_run.dag_id, dag_run.run_id), daemon=True).start()


class RunHistoryPlugin(AirflowPlugin):
    name = "run_history"
    listeners = [RunHistoryListener()]


if __name__ == "__main__":
    import sys

    if "--import-all" in sys.argv:
        import_all()
    else:
        print(__doc__)
