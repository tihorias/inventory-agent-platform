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

from pipeline_lib.contracts import enforce_contract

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

    log.info("Published %s rows to %s (files: %s)", rows, destination, uri)
    return rows
