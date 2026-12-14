"""
daily_batch_pipeline
====================

The main batch pipeline. Each daily run processes ONE M5 business day:

    map_dates ──┬──> land_sales_file ──> load_sales_to_bronze ──┐
                ├──> fetch_weather_to_bronze ───────────────────┤
                └──> sync_spark_code ───────────────────────────┤
                                                                v
                   spark_transform  (Dataproc Serverless: bronze -> silver -> gold)
                                                                |
                                                                v
                   spark_quality_gate  (Dataproc Serverless: QUALITY GATE)
                                                                |
                                                                v
                                                     publish_gold_asset

Airflow does the lightweight work itself (copying a file, calling an API,
loading a few thousand rows) and hands the heavy transformation work to
Spark on Dataproc Serverless: no cluster to manage, billed per second.

Design principles shown here (good to mention in interviews):

1. IDEMPOTENCY - every write REPLACES exactly one date partition
   (GCS object overwrite, BigQuery WRITE_TRUNCATE on `table$YYYYMMDD`,
   Spark dynamic partition overwrite). Running the same day twice gives the
   same result, so retries and backfills are always safe.

2. MEDALLION LAYERS - bronze (raw, in GCS + BigQuery) -> silver (clean
   parquet in the lake) -> gold (star schema in BigQuery).

3. DATA CONTRACTS - every gold table's schema lives in one JSON file that
   both Terraform (creates the table) and Spark (checks its output) use.

4. QUALITY GATE - the quality-gate batch must pass before the gold Asset is
   published. If any check fails, the agent DAG never sees that day's data.

5. DATA-AWARE SCHEDULING - the last task emits an Asset event that triggers
   the agent DAG (Day 2), instead of the agent guessing when data is ready.

Heavy libraries (pandas, google-cloud-*) are imported INSIDE tasks: the DAG
processor re-parses this file constantly, so top-level imports stay light.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pendulum
from airflow.providers.google.cloud.operators.dataproc import DataprocCreateBatchOperator
from airflow.sdk import dag, get_current_context, task

try:  # Airflow 3 task SDK location
    from airflow.sdk.exceptions import AirflowSkipException
except ImportError:  # fallback for versions that still expose it here
    from airflow.exceptions import AirflowSkipException

from common.assets import GOLD_DAILY_SALES
from common.replay import choose_m5_date
from common.settings import (
    BQ_LOCATION,
    BRONZE_SALES_PATH,
    BRONZE_WEATHER_PATH,
    DATASET_BRONZE,
    DATASET_GOLD,
    DATASET_OPS,
    ENV,
    LAKE_BUCKET,
    OPEN_METEO_ARCHIVE_URL,
    PROJECT_ID,
    REGION,
    SOURCE_SALES_PATH,
    SPARK_CODE_DIR,
    SPARK_CODE_PREFIX,
    SPARK_PROPERTIES,
    SPARK_RUNTIME_VERSION,
    SPARK_SERVICE_ACCOUNT,
    SPARK_SUBNET,
    WEATHER_LOCATION,
)

log = logging.getLogger(__name__)

# default_args apply to every task in the DAG.
DEFAULT_ARGS = {
    "owner": "data-platform",
    # Transient failures (network blip, BigQuery 503) are common in the cloud.
    # Because every task is idempotent, retrying is always safe.
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "retry_exponential_backoff": True,
}

# Jinja template that pulls the M5 date computed by `map_dates` at run time.
M5_DATE = "{{ ti.xcom_pull(task_ids='map_dates')['m5_date'] }}"


# -----------------------------------------------------------------------------
# Dataproc batch definition
# -----------------------------------------------------------------------------
def spark_batch(job_file: str) -> dict:
    """Build the Serverless Spark batch request for one of spark/jobs/*.py.

    Dataproc receives:
      - the job script (main_python_file_uri)
      - pipeline_lib.zip, so the job can `import pipeline_lib` (python_file_uris)
      - command-line arguments, including the M5 date (rendered by Airflow)
      - which runtime, service account and subnet to run with
    """
    code_root = f"gs://{LAKE_BUCKET}/{SPARK_CODE_PREFIX}"
    return {
        "pyspark_batch": {
            "main_python_file_uri": f"{code_root}/jobs/{job_file}",
            "python_file_uris": [f"{code_root}/pipeline_lib.zip"],
            "args": [
                "--run-date", M5_DATE,
                "--airflow-run-date", "{{ dag_run.run_after | ds }}",
                "--project", PROJECT_ID,
                "--env", ENV,
                "--lake-bucket", LAKE_BUCKET,
                "--bq-location", BQ_LOCATION,
            ],
        },
        "runtime_config": {
            "version": SPARK_RUNTIME_VERSION,
            "properties": SPARK_PROPERTIES,
        },
        "environment_config": {
            "execution_config": {
                "service_account": SPARK_SERVICE_ACCOUNT,
                "subnetwork_uri": SPARK_SUBNET,
            }
        },
        # Labels show up in billing reports: cost per pipeline and environment.
        "labels": {"pipeline": "daily-batch", "env": ENV, "job": job_file.removesuffix(".py").replace("_", "-")},
    }


def batch_id(prefix: str) -> str:
    """Unique Dataproc batch id per attempt (lowercase letters, digits, hyphens).

    A retry must not reuse the failed attempt's id, so we add a short random
    suffix. The date is kept in the id so batches are easy to find in the
    Google Cloud console.
    """
    return prefix + "-{{ (dag_run.run_after | ds) | replace('-', '') }}-{{ macros.uuid.uuid4().hex[:8] }}"


@dag(
    dag_id="daily_batch_pipeline",
    description="Replays one M5 day: bronze -> Spark silver/gold on Dataproc -> quality gate",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 10, 1, tz="UTC"),
    # catchup=False: when Airflow wakes up after days off, it creates one run,
    # not one per missed day. The replay cursor makes that one run process the
    # next unprocessed day, so nothing is skipped (see common/replay.py).
    catchup=False,
    # One run at a time: runs share the gold dimension tables, and the
    # dimensions are built "as of" the latest ingested day.
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    # Optional: {"m5_date": "2016-03-20"} when triggering by hand reprocesses
    # (or jumps to) a specific day. Normally left empty.
    params={"m5_date": None},
    tags=["batch", "bronze", "silver", "gold", "spark", "dataproc"],
    doc_md=__doc__,
)
def daily_batch_pipeline():

    # -------------------------------------------------------------------------
    # 1. Work out which M5 day this run is responsible for.
    # -------------------------------------------------------------------------
    @task
    def map_dates(run_ds: str) -> dict:
        """Pick the M5 day this run processes: the day after gold's latest day
        (see common/replay.py), or the day this run was given before if it is
        a re-run, or {"m5_date": "YYYY-MM-DD"} passed when triggering by hand.

        The choice is recorded in ops.replay_log, and the return value goes to
        XCom so every later task (including the Spark job arguments) uses the
        same date.
        """
        from google.cloud import bigquery

        ctx = get_current_context()
        run_id = ctx["dag_run"].run_id
        bq = bigquery.Client(project=PROJECT_ID, location=BQ_LOCATION)
        log_table = f"{PROJECT_ID}.{DATASET_OPS}.replay_log"

        def one(sql: str, **params):
            cfg = bigquery.QueryJobConfig(query_parameters=[
                bigquery.ScalarQueryParameter(k, "STRING" if isinstance(v, str) else "DATE", v)
                for k, v in params.items()])
            rows = list(bq.query(sql, job_config=cfg).result())
            return rows[0][0] if rows else None

        previous = one(f"SELECT m5_date FROM `{log_table}` WHERE run_id = @run_id "
                       "ORDER BY assigned_at DESC LIMIT 1", run_id=run_id)
        latest = one(f"SELECT MAX(sale_date) FROM `{PROJECT_ID}.{DATASET_GOLD}.fct_daily_sales`")
        override = (ctx.get("params") or {}).get("m5_date")
        m5_date, source = choose_m5_date(latest, previous,
                                         date.fromisoformat(override) if override else None)
        if m5_date is None:
            # Skipping (not failing) is correct: the replay reached the end of
            # the dataset. Downstream tasks are skipped automatically.
            raise AirflowSkipException(f"Replay finished: gold already ends at {latest}")
        if source != "reused":
            bq.query(f"INSERT INTO `{log_table}` (run_id, m5_date, source, assigned_at) "
                     "VALUES (@run_id, @m5_date, @source, CURRENT_TIMESTAMP())",
                     job_config=bigquery.QueryJobConfig(query_parameters=[
                         bigquery.ScalarQueryParameter("run_id", "STRING", run_id),
                         bigquery.ScalarQueryParameter("m5_date", "DATE", m5_date),
                         bigquery.ScalarQueryParameter("source", "STRING", source)])).result()

        dates = {
            "run_date": run_ds,
            "m5_date": m5_date.isoformat(),  # e.g. 2016-01-15
            "partition": m5_date.strftime("%Y%m%d"),  # e.g. 20160115 (BQ decorator)
        }
        log.info("Run %s processes M5 date %s (%s; gold ended at %s)", run_id, dates["m5_date"], source, latest)
        return dates

    # -------------------------------------------------------------------------
    # 2a. Land the day's sales file in the bronze zone of the lake.
    # -------------------------------------------------------------------------
    @task
    def land_sales_file(dates: dict) -> str:
        """Copy the source file for this day into bronze/ in Cloud Storage.

        In a real company this would be an SFTP pickup or an API export.
        Bronze keeps an exact copy of what we received, so any later bug can
        be fixed by re-processing from bronze without asking the source again.
        """
        from google.cloud import storage

        client = storage.Client(project=PROJECT_ID)
        bucket = client.bucket(LAKE_BUCKET)

        src_name = SOURCE_SALES_PATH.format(d=dates["m5_date"])
        dst_name = BRONZE_SALES_PATH.format(d=dates["m5_date"])

        src_blob = bucket.blob(src_name)
        if not src_blob.exists():
            # Fail loudly: a missing file is a real problem, not a skip.
            raise FileNotFoundError(f"gs://{LAKE_BUCKET}/{src_name} not found. Did you run prepare_m5.py?")

        # copy_blob overwrites the destination if it exists -> idempotent.
        bucket.copy_blob(src_blob, bucket, dst_name)
        uri = f"gs://{LAKE_BUCKET}/{dst_name}"
        log.info("Landed %s", uri)
        return uri

    # -------------------------------------------------------------------------
    # 2b. Load that file into the bronze BigQuery table.
    # -------------------------------------------------------------------------
    @task
    def load_sales_to_bronze(dates: dict, bronze_uri: str) -> int:
        """Load one day into bronze.sales_raw, replacing only that day's partition.

        `sales_raw$20160115` is a "partition decorator": combined with
        WRITE_TRUNCATE it replaces ONLY that day, leaving every other day
        untouched. This is the core of the idempotent design.

        Two audit columns are added on the way in:
          _ingested_at : when we loaded it (Spark uses it to de-duplicate)
          _source_file : which bronze file it came from (row-level lineage)
        """
        import io

        import pandas as pd
        from google.cloud import bigquery, storage

        # Read the parquet file we just landed (a few thousand rows per day).
        gcs = storage.Client(project=PROJECT_ID)
        blob_path = bronze_uri.removeprefix(f"gs://{LAKE_BUCKET}/")
        raw_bytes = gcs.bucket(LAKE_BUCKET).blob(blob_path).download_as_bytes()
        df = pd.read_parquet(io.BytesIO(raw_bytes))

        # Sanity check BEFORE loading: an empty file usually means an upstream
        # export failed. Better to stop here than load nothing.
        if df.empty:
            raise ValueError(f"{bronze_uri} contains no rows")

        df["sale_date"] = pd.to_datetime(df["sale_date"]).dt.date
        df["_ingested_at"] = pd.Timestamp.now(tz="UTC")
        df["_source_file"] = bronze_uri

        bq = bigquery.Client(project=PROJECT_ID)
        table_ref = f"{PROJECT_ID}.{DATASET_BRONZE}.sales_raw"

        # Use the table's own schema (defined in Terraform) and select columns
        # in that order. A missing column raises a KeyError: early and readable.
        schema = bq.get_table(table_ref).schema
        df = df[[field.name for field in schema]]

        job_config = bigquery.LoadJobConfig(
            schema=schema,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        )
        job = bq.load_table_from_dataframe(df, f"{table_ref}${dates['partition']}", job_config=job_config)
        job.result()  # wait; raises if the load job failed

        log.info("Loaded %s rows into %s$%s", len(df), table_ref, dates["partition"])
        return len(df)

    # -------------------------------------------------------------------------
    # 3. Weather: an external API source, joined to sales in gold.
    # -------------------------------------------------------------------------
    @task
    def fetch_weather_to_bronze(dates: dict) -> dict:
        """Fetch the M5 day's weather from Open-Meteo's historical archive.

        Two writes, both idempotent:
          - the RAW JSON response to GCS bronze (exactly what the API returned)
          - one parsed row to bronze.weather_raw$YYYYMMDD
        """
        import json

        import requests
        from google.cloud import bigquery, storage

        params = {
            "latitude": WEATHER_LOCATION["latitude"],
            "longitude": WEATHER_LOCATION["longitude"],
            "start_date": dates["m5_date"],
            "end_date": dates["m5_date"],
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": WEATHER_LOCATION["timezone"],
        }
        # Always set a timeout on network calls: without one, a hung API would
        # block this task (and the whole run) forever.
        response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
        response.raise_for_status()  # 4xx/5xx -> exception -> Airflow retries
        payload = response.json()

        # 1) raw response to the lake
        gcs = storage.Client(project=PROJECT_ID)
        raw_path = BRONZE_WEATHER_PATH.format(d=dates["m5_date"])
        gcs.bucket(LAKE_BUCKET).blob(raw_path).upload_from_string(json.dumps(payload), content_type="application/json")

        # 2) parsed row to BigQuery
        daily = payload["daily"]
        row = {
            "weather_date": daily["time"][0],
            "location": WEATHER_LOCATION["name"],
            "temp_max_c": daily["temperature_2m_max"][0],
            "temp_min_c": daily["temperature_2m_min"][0],
            "precipitation_mm": daily["precipitation_sum"][0],
            "_ingested_at": pendulum.now("UTC").to_iso8601_string(),
            "_source": f"open-meteo archive; gs://{LAKE_BUCKET}/{raw_path}",
        }

        bq = bigquery.Client(project=PROJECT_ID)
        table_ref = f"{PROJECT_ID}.{DATASET_BRONZE}.weather_raw"
        job_config = bigquery.LoadJobConfig(
            schema=bq.get_table(table_ref).schema,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        )
        bq.load_table_from_json([row], f"{table_ref}${dates['partition']}", job_config=job_config).result()

        log.info("Weather for %s: %s", dates["m5_date"], row)
        return row

    # -------------------------------------------------------------------------
    # 4. Ship the current Spark code to Cloud Storage.
    # -------------------------------------------------------------------------
    @task
    def sync_spark_code() -> str:
        """Upload spark/jobs/*.py and a zip of spark/pipeline_lib to GCS.

        Doing this inside the run guarantees the Spark batches always execute
        exactly the code in this repo; there's no separate deploy step to
        forget. The zip includes the contract JSON files.
        """
        import io
        import zipfile
        from pathlib import Path

        from google.cloud import storage

        root = Path(SPARK_CODE_DIR)
        bucket = storage.Client(project=PROJECT_ID).bucket(LAKE_BUCKET)

        # pipeline_lib.zip -> lets each job `import pipeline_lib`
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted((root / "pipeline_lib").rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    zf.write(path, path.relative_to(root))  # keeps the pipeline_lib/ prefix
        bucket.blob(f"{SPARK_CODE_PREFIX}/pipeline_lib.zip").upload_from_string(
            buffer.getvalue(), content_type="application/zip"
        )

        # The job entry points
        for job in sorted((root / "jobs").glob("*.py")):
            bucket.blob(f"{SPARK_CODE_PREFIX}/jobs/{job.name}").upload_from_filename(str(job))

        uri = f"gs://{LAKE_BUCKET}/{SPARK_CODE_PREFIX}"
        log.info("Spark code synced to %s", uri)
        return uri

    # -------------------------------------------------------------------------
    # 5. Spark on Dataproc Serverless: bronze -> silver -> gold.
    # -------------------------------------------------------------------------
    # deferrable=True: while the batch runs (minutes), the task gives its worker
    # slot back and the triggerer polls Dataproc asynchronously. Many long
    # waits then cost almost nothing on the Airflow side.
    spark_transform = DataprocCreateBatchOperator(
        task_id="spark_transform",
        project_id=PROJECT_ID,
        region=REGION,
        batch=spark_batch("transform_daily.py"),
        batch_id=batch_id("transform"),
        deferrable=True,
    )

    # THE QUALITY GATE. Reads gold back from BigQuery, runs every check,
    # records results in ops.dq_results, and fails if any check failed.
    spark_quality_gate = DataprocCreateBatchOperator(
        task_id="spark_quality_gate",
        project_id=PROJECT_ID,
        region=REGION,
        batch=spark_batch("quality_gate.py"),
        batch_id=batch_id("quality"),
        deferrable=True,
        retries=0,  # a failed data check won't fix itself; don't retry it
    )

    # -------------------------------------------------------------------------
    # 6. Announce fresh, checked gold data.
    # -------------------------------------------------------------------------
    @task(outlets=[GOLD_DAILY_SALES])
    def publish_gold_asset(dates: dict) -> None:
        """Emit the gold Asset event (only reached if the quality gate passed).

        `extra` metadata travels with the event, so the agent DAG knows which
        business date just became available without recomputing it.
        """
        context = get_current_context()
        context["outlet_events"][GOLD_DAILY_SALES].extra = {
            "m5_date": dates["m5_date"],
            "run_date": dates["run_date"],
            "env": ENV,
        }
        log.info("Published %s for M5 date %s", GOLD_DAILY_SALES.name, dates["m5_date"])

    # -------------------------------------------------------------------------
    # 7. (Day 3) Reconcile the live stream against the official daily file.
    # -------------------------------------------------------------------------
    @task(retries=1)
    def reconcile_stream(dates: dict) -> dict:
        """Compare what the POS stream reported for this day (after removing
        duplicate event_ids) with what the daily batch file says, per store.

        Never fails the pipeline: a stream problem is recorded in
        ops.stream_reconciliation for the dashboard, the batch is still the
        source of truth.
        """
        from google.cloud import bigquery

        bq = bigquery.Client(project=PROJECT_ID, location=BQ_LOCATION)
        d = dates["m5_date"]
        sql = f"""
            WITH events AS (
              SELECT event_id, store_id, units, publish_time,
                     DATE(SAFE.PARSE_TIMESTAMP('%Y-%m-%dT%H:%M:%S', event_ts)) AS sale_date
              FROM `{PROJECT_ID}.{DATASET_BRONZE}.sale_events_stream`
              WHERE publish_time >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 30 DAY)
            ),
            raw AS (SELECT store_id, COUNT(*) AS raw_events FROM events WHERE sale_date = @d GROUP BY 1),
            dedup AS (
              SELECT store_id, SUM(units) AS units, COUNT(*) AS events FROM (
                SELECT * FROM events WHERE sale_date = @d
                QUALIFY ROW_NUMBER() OVER (PARTITION BY event_id ORDER BY publish_time) = 1)
              GROUP BY 1
            ),
            batch AS (
              SELECT store_id, SUM(units) AS units FROM `{PROJECT_ID}.{ENV}_gold.fct_daily_sales`
              WHERE sale_date = @d GROUP BY 1
            )
            SELECT b.store_id, b.units AS batch_units, s.units AS stream_units, s.events AS stream_events,
                   r.raw_events - s.events AS duplicates_dropped
            FROM batch b LEFT JOIN dedup s USING (store_id) LEFT JOIN raw r USING (store_id)
        """
        try:
            rows = list(bq.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=[
                bigquery.ScalarQueryParameter("d", "DATE", d)])).result())
        except Exception as exc:  # e.g. the stream table doesn't exist yet
            log.warning("Stream reconciliation skipped: %s", exc)
            return {"status": "SKIPPED", "reason": str(exc)[:200]}

        now = pendulum.now("UTC").to_iso8601_string()
        out = []
        for r in rows:
            stream = r.stream_units
            status = "NO_STREAM" if stream is None else ("MATCH" if stream == r.batch_units else "MISMATCH")
            out.append({"m5_date": d, "store_id": r.store_id, "batch_units": r.batch_units,
                        "stream_units": stream, "stream_events": r.stream_events,
                        "duplicates_dropped": r.duplicates_dropped,
                        "diff_units": None if stream is None else stream - r.batch_units,
                        "status": status, "checked_at": now})
        table = f"{PROJECT_ID}.{ENV}_ops.stream_reconciliation"
        bq.load_table_from_json(out, f"{table}${dates['partition']}", job_config=bigquery.LoadJobConfig(
            schema=bq.get_table(table).schema,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE)).result()
        summary = {s: sum(1 for o in out if o["status"] == s) for s in ("MATCH", "MISMATCH", "NO_STREAM")}
        log.info("Stream reconciliation for %s: %s", d, summary)
        return summary

    # -------------------------------------------------------------------------
    # Wiring. TaskFlow calls create dependencies from the data passed between
    # them; `>>` adds the rest.
    # -------------------------------------------------------------------------
    # run_after (not ds): manual and "next day" runs may have no logical date.
    dates = map_dates("{{ dag_run.run_after | ds }}")
    landed_uri = land_sales_file(dates)
    sales_loaded = load_sales_to_bronze(dates, landed_uri)
    weather_loaded = fetch_weather_to_bronze(dates)
    code_synced = sync_spark_code()

    dates >> code_synced  # don't upload code for a day that will be skipped
    [sales_loaded, weather_loaded, code_synced] >> spark_transform >> spark_quality_gate
    spark_quality_gate >> publish_gold_asset(dates)
    spark_quality_gate >> reconcile_stream(dates)


daily_batch_pipeline()
