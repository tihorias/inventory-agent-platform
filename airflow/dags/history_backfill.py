"""
history_backfill
================

Loads a whole RANGE of historical days into silver and gold in one Spark
batch (manual trigger only). Gives the forecasting model enough history to
retrain on, without replaying hundreds of days one by one.

    resolve_range ──> load_weather_range ──┐
                  └─> sync_spark_code ─────┴─> spark_history_load ──> publish_history

Defaults: from 2015-01-01 up to the day before the first day already in gold
(so it never touches days the daily pipeline owns). Override with params
{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"} when triggering.

Idempotent: weather rows for the range are replaced, silver partitions are
overwritten, gold uses an atomic delete+insert for the range.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pendulum
from airflow.providers.google.cloud.operators.dataproc import DataprocCreateBatchOperator
from airflow.sdk import dag, get_current_context, task

from common.assets import GOLD_HISTORY
from common.replay import M5_FIRST_DATE
from common.settings import (
    BQ_LOCATION, DATASET_BRONZE, DATASET_GOLD, ENV, LAKE_BUCKET, OPEN_METEO_ARCHIVE_URL, PROJECT_ID,
    REGION, WEATHER_LOCATION,
)
from common.spark import batch_config, upload_spark_code

log = logging.getLogger(__name__)


@dag(
    dag_id="history_backfill",
    schedule=None,  # manual: history is loaded deliberately, once
    start_date=pendulum.datetime(2026, 10, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "data-platform", "retries": 1, "retry_delay": timedelta(minutes=2)},
    params={"start": "2015-01-01", "end": None},
    tags=["batch", "history", "dataproc", "gold"],
    doc_md=__doc__,
)
def history_backfill():

    @task
    def resolve_range() -> dict:
        from google.cloud import bigquery

        params = get_current_context()["params"]
        start = date.fromisoformat(params.get("start") or "2015-01-01")
        if params.get("end"):
            end = date.fromisoformat(params["end"])
        else:
            client = bigquery.Client(project=PROJECT_ID, location=BQ_LOCATION)
            first = next(iter(client.query(
                f"SELECT MIN(sale_date) d FROM `{PROJECT_ID}.{DATASET_GOLD}.fct_daily_sales`").result())).d
            end = (first - timedelta(days=1)) if first else date(2016, 2, 8)
        start = max(start, M5_FIRST_DATE)
        if end < start:
            raise ValueError(
                f"Nothing to load: gold already starts on or before {start}. "
                'To reload a range, trigger with params {"start": ..., "end": ...}.')
        log.info("History range %s..%s (%d days)", start, end, (end - start).days + 1)
        return {"start": start.isoformat(), "end": end.isoformat()}

    @task
    def load_weather_range(rng: dict) -> int:
        """One Open-Meteo call for the whole range -> bronze (raw JSON + rows)."""
        import json

        import requests
        from google.cloud import bigquery, storage

        params = {
            "latitude": WEATHER_LOCATION["latitude"], "longitude": WEATHER_LOCATION["longitude"],
            "start_date": rng["start"], "end_date": rng["end"],
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": WEATHER_LOCATION["timezone"],
        }
        response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
        raw_path = f"bronze/weather/history_{rng['start']}_{rng['end']}.json"
        storage.Client(project=PROJECT_ID).bucket(LAKE_BUCKET).blob(raw_path).upload_from_string(
            json.dumps(payload), content_type="application/json")

        daily = payload["daily"]
        now = pendulum.now("UTC").to_iso8601_string()
        rows = [{
            "weather_date": day, "location": WEATHER_LOCATION["name"], "temp_max_c": tmax,
            "temp_min_c": tmin, "precipitation_mm": rain, "_ingested_at": now,
            "_source": f"open-meteo archive; gs://{LAKE_BUCKET}/{raw_path}",
        } for day, tmax, tmin, rain in zip(daily["time"], daily["temperature_2m_max"],
                                           daily["temperature_2m_min"], daily["precipitation_sum"])]

        bq = bigquery.Client(project=PROJECT_ID, location=BQ_LOCATION)
        table = f"{PROJECT_ID}.{DATASET_BRONZE}.weather_raw"
        # Replace the range: delete, then append (idempotent on re-run).
        bq.query(f"DELETE FROM `{table}` WHERE weather_date BETWEEN @s AND @e",
                 job_config=bigquery.QueryJobConfig(query_parameters=[
                     bigquery.ScalarQueryParameter("s", "DATE", rng["start"]),
                     bigquery.ScalarQueryParameter("e", "DATE", rng["end"])])).result()
        bq.load_table_from_json(rows, table, job_config=bigquery.LoadJobConfig(
            schema=bq.get_table(table).schema,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND)).result()
        log.info("Loaded %d weather days", len(rows))
        return len(rows)

    @task
    def sync_spark_code() -> str:
        return upload_spark_code()

    spark_history_load = DataprocCreateBatchOperator(
        task_id="spark_history_load",
        project_id=PROJECT_ID,
        region=REGION,
        batch=batch_config(
            "history_load.py",
            ["--start", "{{ ti.xcom_pull(task_ids='resolve_range')['start'] }}",
             "--end", "{{ ti.xcom_pull(task_ids='resolve_range')['end'] }}",
             "--airflow-run-date", "{{ dag_run.run_after | ds }}",
             "--project", PROJECT_ID, "--env", ENV, "--lake-bucket", LAKE_BUCKET,
             "--bq-location", BQ_LOCATION],
            pipeline="history-backfill",
            # ~400 days at once: allow a few more executors than the daily job.
            properties={"spark.executor.instances": "2", "spark.dynamicAllocation.maxExecutors": "4",
                        "spark.sql.shuffle.partitions": "32"},
        ),
        batch_id="history-{{ macros.uuid.uuid4().hex[:12] }}",
        deferrable=True,
        retries=0,  # a failed range check won't fix itself
    )

    @task(outlets=[GOLD_HISTORY])
    def publish_history(rng: dict) -> None:
        get_current_context()["outlet_events"][GOLD_HISTORY].extra = rng
        log.info("History %s..%s published", rng["start"], rng["end"])

    rng = resolve_range()
    weather = load_weather_range(rng)
    code = sync_spark_code()
    [weather, code] >> spark_history_load >> publish_history(rng)


history_backfill()
