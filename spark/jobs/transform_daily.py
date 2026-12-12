"""
transform_daily.py - Dataproc Serverless PySpark job: bronze -> silver -> gold.

Submitted by the Airflow task `spark_transform` once per pipeline run, for
ONE M5 business date (--run-date). Steps:

    1. Read the day's bronze rows from BigQuery (partition-filtered).
    2. SILVER: clean + de-duplicate, write parquet to the lake
       (gs://<lake>/silver/<table>/), overwriting only that day's partition.
    3. GOLD: build the star schema from silver.
    4. PUBLISH each gold table: enforce its contract, write parquet, load into
       BigQuery (fact tables: one partition; dimensions: whole table).

Everything is idempotent: running the same date twice produces the same
tables, so Airflow retries and backfills are always safe.

Local run (for debugging, needs GCP credentials and the connector jar):
    spark-submit --py-files pipeline_lib.zip transform_daily.py --run-date 2016-01-10 ...
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pipeline_lib import transforms as t
from pipeline_lib.storage import publish, read_bigquery

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("transform_daily")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-date", required=True, help="M5 business date, YYYY-MM-DD")
    p.add_argument("--airflow-run-date", default=None, help="Airflow logical date (for logs)")
    p.add_argument("--project", required=True)
    p.add_argument("--env", default="dev", choices=["dev", "prod"])
    p.add_argument("--lake-bucket", required=True)
    p.add_argument("--bq-location", default="US")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_date = date.fromisoformat(args.run_date)
    loaded_at = datetime.now(timezone.utc).replace(tzinfo=None)  # stored as UTC
    bronze_ds, gold_ds = f"{args.env}_bronze", f"{args.env}_gold"
    lake = f"gs://{args.lake_bucket}"

    spark = SparkSession.builder.appName(f"transform-daily-{args.run_date}").getOrCreate()
    # Overwrite ONLY the partitions present in the DataFrame being written,
    # not the whole folder. This is what makes silver writes idempotent.
    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")
    # Write timestamps in the standard parquet type BigQuery reads natively.
    spark.conf.set("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    spark.conf.set("spark.sql.shuffle.partitions", "8")

    log.info("Transforming M5 date %s (Airflow run %s, env %s)", run_date, args.airflow_run_date, args.env)

    # ------------------------------------------------------------------ 1. bronze
    day_filter = f"sale_date = '{run_date.isoformat()}'"
    bronze_sales = read_bigquery(spark, args.project, f"{bronze_ds}.sales_raw", day_filter)
    bronze_weather = read_bigquery(
        spark, args.project, f"{bronze_ds}.weather_raw", f"weather_date = '{run_date.isoformat()}'"
    )
    bronze_calendar = read_bigquery(spark, args.project, f"{bronze_ds}.calendar_raw")
    bronze_prices = read_bigquery(spark, args.project, f"{bronze_ds}.sell_prices_raw")

    # ------------------------------------------------------------------ 2. silver
    sales_day = t.clean_sales(bronze_sales).cache()
    if sales_day.limit(1).count() == 0:
        # Fail loudly: an empty day means ingestion broke upstream.
        raise RuntimeError(f"No bronze sales for {run_date}; did the load task run?")

    weather_day = t.clean_weather(bronze_weather)
    calendar = t.clean_calendar(bronze_calendar).cache()
    prices = t.clean_prices(bronze_prices).cache()

    # partitionBy + dynamic overwrite: replaces only sale_date=<run_date>/.
    sales_day.coalesce(1).write.mode("overwrite").partitionBy("sale_date").parquet(f"{lake}/silver/sales")
    weather_day.coalesce(1).write.mode("overwrite").partitionBy("weather_date").parquet(f"{lake}/silver/weather")
    # Reference data is small and static: replace it whole.
    calendar.coalesce(1).write.mode("overwrite").parquet(f"{lake}/silver/calendar")
    prices.coalesce(1).write.mode("overwrite").parquet(f"{lake}/silver/prices")

    # Every day ingested so far (for the dimensions). Partition discovery
    # turns the sale_date=... folders back into a column.
    all_sales = spark.read.parquet(f"{lake}/silver/sales").withColumn("sale_date", F.col("sale_date").cast("date"))

    # "As of" = the latest day we know about. Using max(...) rather than the
    # run date means re-running an OLD day never shrinks the dimensions.
    latest_day = all_sales.agg(F.max("sale_date")).first()[0]
    as_of = max(run_date, latest_day)

    # ------------------------------------------------------------------ 3. gold
    fct = t.build_fct_daily_sales(sales_day, calendar, prices, weather_day, loaded_at).cache()
    agg = t.build_agg_daily_store_sales(fct, loaded_at)
    price_history = t.build_price_history(prices, calendar, as_of).cache()
    dims = {
        "dim_date": t.build_dim_date(calendar),
        "dim_store": t.build_dim_store(all_sales),
        "dim_item": t.build_dim_item(all_sales, price_history),
        "dim_item_price_history": price_history,
    }

    # ------------------------------------------------------------------ 4. publish
    common = dict(project=args.project, dataset=gold_ds, lake_bucket=args.lake_bucket, bq_location=args.bq_location)
    summary = {
        # Dimensions first, so the facts' foreign keys always have a parent.
        **{name: publish(spark, df, table=name, **common) for name, df in dims.items()},
        "fct_daily_sales": publish(spark, fct, table="fct_daily_sales", partition_date=run_date, **common),
        "agg_daily_store_sales": publish(
            spark, agg, table="agg_daily_store_sales", partition_date=run_date, **common
        ),
    }

    # One JSON line in the logs: easy to find in Cloud Logging and in Airflow.
    log.info("SUMMARY %s", json.dumps({"m5_date": run_date.isoformat(), "rows_published": summary}))
    spark.stop()


if __name__ == "__main__":
    main()
