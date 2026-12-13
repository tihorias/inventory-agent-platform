"""Storage helpers: read BigQuery, write parquet, publish to BigQuery.

PUBLISHING PATTERN (why not write to BigQuery straight from Spark?)
-------------------------------------------------------------------
The Spark-BigQuery connector reads very well, but its "overwrite only this
partition" mode has a history of edge cases where it replaced the WHOLE
table. For an idempotent pipeline that's unacceptable, so we publish in two
explicit steps:

    1. Spark writes the day's result as parquet to Cloud Storage
           gs://<lake>/gold/<table>/dt=YYYY-MM-DD/
       (overwriting that folder = idempotent).
    2. A BigQuery LOAD job copies those files into `table$YYYYMMDD` with
       WRITE_TRUNCATE, which replaces exactly that one partition.

Load jobs are free in BigQuery, and every published version also exists as
parquet in the lake, which is handy for debugging and reprocessing.
"""

from __future__ import annotations

import logging
from datetime import date

from pyspark.sql import DataFrame, SparkSession

from pipeline_lib.contracts import enforce_contract, load_contract

log = logging.getLogger(__name__)


def read_bigquery(spark: SparkSession, project: str, table: str, row_filter: str | None = None) -> DataFrame:
    """Read a BigQuery table through the Spark-BigQuery connector.

    `row_filter` is pushed down to BigQuery, so reading one day from a
    date-partitioned table only scans that partition.
    """
    reader = spark.read.format("bigquery").option("table", f"{project}.{table}").option("parentProject", project)
    if row_filter:
        reader = reader.option("filter", row_filter)
    return reader.load()


def publish(
    spark: SparkSession,
    df: DataFrame,
    *,
    project: str,
    dataset: str,
    table: str,
    lake_bucket: str,
    bq_location: str,
    partition_date: date | None = None,
) -> int:
    """Enforce the contract, write parquet to the lake, load into BigQuery.

    partition_date=None  -> the whole table is replaced (small dimensions)
    partition_date=<day> -> only that day's partition is replaced (facts)

    Returns the number of rows published.
    """
    from google.cloud import bigquery  # pre-installed on Dataproc runtimes

    checked = enforce_contract(spark, df, table).cache()
    rows = checked.count()

    folder = f"dt={partition_date.isoformat()}" if partition_date else "current"
    uri = f"gs://{lake_bucket}/gold/{table}/{folder}"

    # Small outputs: one file is easier to inspect and loads faster than
    # dozens of tiny files.
    checked.coalesce(1).write.mode("overwrite").parquet(uri)

    destination = f"{project}.{dataset}.{table}"
    if partition_date:
        destination += f"${partition_date.strftime('%Y%m%d')}"  # partition decorator

    client = bigquery.Client(project=project, location=bq_location)
    job = client.load_table_from_uri(
        f"{uri}/*.parquet",
        destination,
        job_config=bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        ),
    )
    job.result()  # raises if the load failed
    checked.unpersist()

    if partition_date is None:
        # A whole-table WRITE_TRUNCATE takes its schema from the parquet files,
        # which carry no column descriptions, so BigQuery drops them (and
        # Terraform then reports "changes" on every plan). Put them back.
        restore_descriptions(client, f"{project}.{dataset}.{table}", table)

    log.info("Published %s rows to %s (files: %s)", rows, destination, uri)
    return rows


def restore_descriptions(client, table_id: str, contract_table: str) -> None:
    """Copy column descriptions from the contract onto the BigQuery table.

    Only descriptions change (a metadata update, no data rewritten), so it
    is cheap and safe to run after every full-table publish.
    """
    from google.cloud import bigquery

    wanted = {f["name"]: f.get("description") for f in load_contract(contract_table)}
    table = client.get_table(table_id)
    new_schema, changed = [], False
    for field in table.schema:
        desc = wanted.get(field.name)
        if desc and field.description != desc:
            api = field.to_api_repr()
            api["description"] = desc
            field = bigquery.SchemaField.from_api_repr(api)
            changed = True
        new_schema.append(field)
    if changed:
        table.schema = new_schema
        client.update_table(table, ["schema"])


def publish_range(
    spark: SparkSession,
    df: DataFrame,
    *,
    project: str,
    dataset: str,
    table: str,
    partition_column: str,
    start: date,
    end: date,
    lake_bucket: str,
    bq_location: str,
) -> int:
    """Bulk version of publish(): replace a whole RANGE of daily partitions.

    Used by the historical load, where hundreds of days arrive at once. One
    load job per day would work but is slow; instead:

        1. enforce the contract, write parquet for the range to the lake
        2. load all of it into a staging table (one load job)
        3. in ONE BigQuery transaction: delete the range from the real
           table, insert from staging, then drop staging

    The transaction makes it atomic (readers never see a half-replaced
    range) and the delete-then-insert makes it idempotent (re-running the
    same range gives the same table).
    """
    from google.cloud import bigquery

    checked = enforce_contract(spark, df, table).cache()
    rows = checked.count()
    uri = f"gs://{lake_bucket}/gold/{table}/history_{start.isoformat()}_{end.isoformat()}"
    checked.repartition(8).write.mode("overwrite").parquet(uri)

    client = bigquery.Client(project=project, location=bq_location)
    target = f"{project}.{dataset}.{table}"
    staging = f"{target}__staging"
    client.load_table_from_uri(
        f"{uri}/*.parquet",
        staging,
        job_config=bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        ),
    ).result()

    columns = ", ".join(f["name"] for f in load_contract(table))
    script = f"""
        BEGIN TRANSACTION;
        DELETE FROM `{target}` WHERE {partition_column} BETWEEN @start AND @end;
        INSERT INTO `{target}` ({columns}) SELECT {columns} FROM `{staging}`;
        COMMIT TRANSACTION;
    """
    client.query(script, job_config=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter("start", "DATE", start),
        bigquery.ScalarQueryParameter("end", "DATE", end),
    ])).result()
    client.delete_table(staging, not_found_ok=True)
    checked.unpersist()
    log.info("Published %s rows to %s for %s..%s (files: %s)", rows, target, start, end, uri)
    return rows
