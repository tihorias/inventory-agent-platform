"""
quality_gate.py - Dataproc Serverless PySpark job: the pipeline's QUALITY GATE.

Runs AFTER transform_daily.py, reading the freshly published gold tables
back from BigQuery (so it tests what consumers will actually see).

    1. Run every check in pipeline_lib.quality.
    2. Record ALL results in <env>_ops.dq_results for the run's date
       (the dashboard charts the pass rate over time).
    3. If any check failed, exit with an error. The Airflow task fails, and
       the gold Asset is NOT published, so the agent DAG never runs on bad data.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime, timezone

from pyspark.sql import SparkSession

from pipeline_lib import quality as q
from pipeline_lib.storage import read_bigquery

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("quality_gate")

VALID_STORES = ["CA_1", "CA_2", "CA_3", "CA_4"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-date", required=True, help="M5 business date, YYYY-MM-DD")
    p.add_argument("--airflow-run-date", default=None)
    p.add_argument("--project", required=True)
    p.add_argument("--env", default="dev", choices=["dev", "prod"])
    p.add_argument("--lake-bucket", required=True)
    p.add_argument("--bq-location", default="US")
    return p.parse_args()


def record_results(results: list[q.CheckResult], args: argparse.Namespace, run_date: date) -> None:
    """Replace this date's partition of ops.dq_results with the new results.

    WRITE_TRUNCATE on the partition keeps it idempotent: re-running the gate
    for a day replaces that day's results instead of adding duplicates.
    """
    from google.cloud import bigquery

    checked_at = datetime.now(timezone.utc).isoformat()
    rows = [
        {
            "m5_date": run_date.isoformat(),
            "airflow_run_date": args.airflow_run_date,
            "check_name": r.check_name,
            "table_name": r.table_name,
            "status": r.status,
            "failed_rows": r.failed_rows,
            "details": r.details,
            "checked_at": checked_at,
        }
        for r in results
    ]
    client = bigquery.Client(project=args.project, location=args.bq_location)
    table = f"{args.project}.{args.env}_ops.dq_results"
    client.load_table_from_json(
        rows,
        f"{table}${run_date.strftime('%Y%m%d')}",
        job_config=bigquery.LoadJobConfig(
            schema=client.get_table(table).schema,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        ),
    ).result()


def main() -> None:
    args = parse_args()
    run_date = date.fromisoformat(args.run_date)
    gold = f"{args.env}_gold"

    spark = SparkSession.builder.appName(f"quality-gate-{args.run_date}").getOrCreate()
    spark.conf.set("spark.sql.shuffle.partitions", "8")

    fct = read_bigquery(spark, args.project, f"{gold}.fct_daily_sales", f"sale_date = '{run_date.isoformat()}'").cache()
    agg = read_bigquery(spark, args.project, f"{gold}.agg_daily_store_sales", f"sale_date = '{run_date.isoformat()}'")
    dim_item = read_bigquery(spark, args.project, f"{gold}.dim_item").cache()
    dim_store = read_bigquery(spark, args.project, f"{gold}.dim_store")
    dim_date = read_bigquery(spark, args.project, f"{gold}.dim_date")
    history = read_bigquery(spark, args.project, f"{gold}.dim_item_price_history")

    results = [
        # Completeness
        q.partition_not_empty(fct, "fct_daily_sales"),
        q.partition_not_empty(agg, "agg_daily_store_sales"),
        q.weather_present(fct),
        # Uniqueness (grain)
        q.unique_key(fct, "fct_daily_sales", ["sale_date", "store_id", "item_id"]),
        q.unique_key(dim_item, "dim_item", ["item_id"]),
        q.unique_key(dim_store, "dim_store", ["store_id"]),
        q.unique_key(dim_date, "dim_date", ["date_key"]),
        # Validity
        q.not_null(fct, "fct_daily_sales", ["sale_date", "store_id", "item_id", "units"]),
        q.accepted_values(fct, "fct_daily_sales", "store_id", VALID_STORES),
        q.revenue_consistent(fct),
        # Referential integrity (star schema)
        q.referential_integrity(fct, "item_id", dim_item, "item_id", "fct_daily_sales"),
        q.referential_integrity(fct, "store_id", dim_store, "store_id", "fct_daily_sales"),
        q.referential_integrity(fct, "sale_date", dim_date, "date_key", "fct_daily_sales"),
        # SCD2 correctness
        q.scd2_one_current_version(history),
    ]

    for r in results:
        log.info("%-5s %-40s %-24s %s", r.status, r.check_name, r.table_name, r.details)

    record_results(results, args, run_date)
    spark.stop()

    failed = [r for r in results if not r.passed]
    if failed:
        log.error("QUALITY GATE FAILED: %s", ", ".join(f"{r.table_name}.{r.check_name}" for r in failed))
        sys.exit(1)  # non-zero exit -> Dataproc batch FAILED -> Airflow task FAILED
    log.info("QUALITY GATE PASSED: %d checks", len(results))


if __name__ == "__main__":
    main()
