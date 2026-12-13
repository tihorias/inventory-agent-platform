"""
history_load.py - Dataproc Serverless PySpark job: BULK historical load.

The daily pipeline loads one day at a time (the right pattern for live data).
Training a forecasting model needs much more history than the 35 replayed
days, and replaying 400 days one by one would take ~40 hours of daily runs.
This job loads a whole date RANGE in one Spark batch instead:

    source archive (gs://<lake>/source/m5_sales/date=...)   <- immutable raw files
        -> silver/sales and silver/weather  (one partition per day)
        -> gold fct_daily_sales + agg_daily_store_sales for the range
           (publish_range: one atomic delete+insert per table)
        -> range quality checks -> ops.dq_results (check names "history_*")

Same transforms, same contracts and same checks as the daily job, so history
and daily data are indistinguishable downstream. Safe to re-run: the range is
replaced, never appended.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pipeline_lib import quality as q
from pipeline_lib import transforms as t
from pipeline_lib.storage import publish_range, read_bigquery

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("history_load")

VALID_STORES = ["CA_1", "CA_2", "CA_3", "CA_4"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True, help="first M5 date, YYYY-MM-DD")
    p.add_argument("--end", required=True, help="last M5 date, YYYY-MM-DD (inclusive)")
    p.add_argument("--airflow-run-date", default=None)
    p.add_argument("--project", required=True)
    p.add_argument("--env", default="dev", choices=["dev", "prod"])
    p.add_argument("--lake-bucket", required=True)
    p.add_argument("--bq-location", default="US")
    return p.parse_args()


def record_results(results, args, end: date) -> None:
    """Store the range checks under the range's last day (append-safe: that
    day has no daily-pipeline checks because history ends before the replay)."""
    from google.cloud import bigquery

    checked_at = datetime.now(timezone.utc).isoformat()
    rows = [{
        "m5_date": end.isoformat(), "airflow_run_date": args.airflow_run_date,
        "check_name": f"history_{r.check_name}", "table_name": r.table_name, "status": r.status,
        "failed_rows": r.failed_rows, "details": f"{args.start}..{args.end}: {r.details}",
        "checked_at": checked_at,
    } for r in results]
    client = bigquery.Client(project=args.project, location=args.bq_location)
    table = f"{args.project}.{args.env}_ops.dq_results"
    client.load_table_from_json(rows, f"{table}${end.strftime('%Y%m%d')}", job_config=bigquery.LoadJobConfig(
        schema=client.get_table(table).schema,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )).result()


def main() -> None:
    args = parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if end < start:
        raise ValueError("--end must not be before --start")
    loaded_at = datetime.now(timezone.utc).replace(tzinfo=None)
    bronze_ds, gold_ds = f"{args.env}_bronze", f"{args.env}_gold"
    lake = f"gs://{args.lake_bucket}"

    spark = SparkSession.builder.appName(f"history-load-{start}-{end}").getOrCreate()
    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")
    spark.conf.set("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    spark.conf.set("spark.sql.shuffle.partitions", "32")  # ~800k rows: a bit more parallelism than daily

    log.info("Historical load %s..%s (%d days, env %s)", start, end, (end - start).days + 1, args.env)

    # --------------------------------------------------------------- 1. read
    # The source archive is partitioned by date=YYYY-MM-DD, so this filter
    # prunes partitions: Spark only lists and reads the requested days.
    raw = (spark.read.option("basePath", f"{lake}/source/m5_sales")
           .parquet(f"{lake}/source/m5_sales")
           .where(F.col("date").between(F.lit(start), F.lit(end)))
           .withColumn("_ingested_at", F.lit(loaded_at).cast("timestamp")))
    weather_raw = read_bigquery(spark, args.project, f"{bronze_ds}.weather_raw",
                                f"weather_date BETWEEN '{start}' AND '{end}'")
    calendar = t.clean_calendar(read_bigquery(spark, args.project, f"{bronze_ds}.calendar_raw")).cache()
    prices = t.clean_prices(read_bigquery(spark, args.project, f"{bronze_ds}.sell_prices_raw")).cache()

    # --------------------------------------------------------------- 2. silver
    sales = t.clean_sales(raw).cache()
    days_found = sales.select("sale_date").distinct().count()
    expected_days = (end - start).days + 1
    if days_found != expected_days:
        raise RuntimeError(f"Source archive has {days_found} of {expected_days} days for {start}..{end}")
    weather = t.clean_weather(weather_raw).cache()

    # One file per day; dynamic overwrite replaces only these days' folders.
    sales.repartition("sale_date").write.mode("overwrite").partitionBy("sale_date").parquet(f"{lake}/silver/sales")
    weather.repartition("weather_date").write.mode("overwrite").partitionBy("weather_date").parquet(
        f"{lake}/silver/weather")

    # --------------------------------------------------------------- 3. gold
    fct = t.build_fct_daily_sales(sales, calendar, prices, weather, loaded_at).cache()
    agg = t.build_agg_daily_store_sales(fct, loaded_at)
    common = dict(project=args.project, dataset=gold_ds, lake_bucket=args.lake_bucket,
                  bq_location=args.bq_location, start=start, end=end)
    rows = {
        "fct_daily_sales": publish_range(spark, fct, table="fct_daily_sales", partition_column="sale_date", **common),
        "agg_daily_store_sales": publish_range(spark, agg, table="agg_daily_store_sales",
                                               partition_column="sale_date", **common),
    }

    # --------------------------------------------------------------- 4. checks
    dim_item = read_bigquery(spark, args.project, f"{gold_ds}.dim_item")
    dim_date = read_bigquery(spark, args.project, f"{gold_ds}.dim_date")
    results = [
        q.unique_key(fct, "fct_daily_sales", ["sale_date", "store_id", "item_id"]),
        q.not_null(fct, "fct_daily_sales", ["sale_date", "store_id", "item_id", "units"]),
        q.accepted_values(fct, "fct_daily_sales", "store_id", VALID_STORES),
        q.revenue_consistent(fct),
        q.weather_present(fct),
        q.referential_integrity(fct, "item_id", dim_item, "item_id", "fct_daily_sales"),
        q.referential_integrity(fct, "sale_date", dim_date, "date_key", "fct_daily_sales"),
    ]
    for r in results:
        log.info("%-5s %-32s %s", r.status, r.check_name, r.details)
    record_results(results, args, end)

    log.info("SUMMARY %s", json.dumps({"start": str(start), "end": str(end), "days": days_found,
                                       "rows_published": rows}))
    spark.stop()
    failed = [r for r in results if not r.passed]
    if failed:
        log.error("HISTORY CHECKS FAILED: %s", ", ".join(r.check_name for r in failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
