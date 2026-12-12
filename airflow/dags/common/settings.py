"""Central configuration, read from environment variables.

Every DAG imports names from here instead of hard-coding project ids or
dataset names, so switching dev -> prod is one environment variable
(PIPELINE_ENV) and nothing in the DAG code changes.

Values come from the .env file (docker-compose passes it to the containers).
`.get()` with defaults is used so DAG files still PARSE in tests where the
variables aren't set; tasks that actually call GCP would fail loudly then.
"""

from __future__ import annotations

import os

# --- GCP ---------------------------------------------------------------------
PROJECT_ID: str = os.environ.get("GCP_PROJECT_ID", "")
REGION: str = os.environ.get("GCP_REGION", "us-central1")
BQ_LOCATION: str = os.environ.get("BQ_LOCATION", "US")

# --- Environment (dev / prod) --------------------------------------------------
# Dataset names are "<env>_<layer>", matching infra/terraform/bigquery.tf.
# (Silver lives in the lake as parquet, so it has no BigQuery dataset.)
ENV: str = os.environ.get("PIPELINE_ENV", "dev")
DATASET_BRONZE = f"{ENV}_bronze"
DATASET_GOLD = f"{ENV}_gold"
DATASET_OPS = f"{ENV}_ops"

# --- Buckets -----------------------------------------------------------------
LAKE_BUCKET: str = os.environ.get("LAKE_BUCKET", f"{PROJECT_ID}-lake")
MODELS_BUCKET: str = os.environ.get("MODELS_BUCKET", f"{PROJECT_ID}-models")

# Paths inside the lake bucket. {d} is filled with the M5 date (YYYY-MM-DD).
# Hive-style "date=" / "dt=" folders are a standard convention that tools like
# BigQuery external tables and Spark understand as partitions.
SOURCE_SALES_PATH = "source/m5_sales/date={d}/sales.parquet"  # replay source
BRONZE_SALES_PATH = "bronze/sales/dt={d}/sales.parquet"  # what we ingested
BRONZE_WEATHER_PATH = "bronze/weather/dt={d}/weather.json"  # raw API response

# --- Spark on Dataproc Serverless --------------------------------------------
# Local folder (mounted into the Airflow containers) holding the Spark code.
SPARK_CODE_DIR = "/opt/airflow/spark"
# Where the sync task uploads that code for Dataproc to run.
SPARK_CODE_PREFIX = "code/spark"
# Serverless Spark runtime. 3.0 = Spark 4.0, Python 3.12, BigQuery connector
# pre-installed. Bump this when Google releases a newer GA runtime.
SPARK_RUNTIME_VERSION: str = os.environ.get("SPARK_RUNTIME_VERSION", "3.0")
# The service account the batches RUN AS (created in infra/terraform/iam.tf).
SPARK_SERVICE_ACCOUNT: str = os.environ.get(
    "SPARK_SERVICE_ACCOUNT", f"spark-runner@{PROJECT_ID}.iam.gserviceaccount.com"
)
# The subnet the batches run in (created in infra/terraform/network.tf).
SPARK_SUBNET: str = os.environ.get(
    "SPARK_SUBNET", f"projects/{PROJECT_ID}/regions/{REGION}/subnetworks/spark-subnet"
)
# Spark settings for every batch. The defaults (1 driver + 2 executors,
# 4 vCPUs each = 12 DCUs) are the serverless minimum; capping the executor
# count keeps each run's cost predictable for this small daily volume.
SPARK_PROPERTIES = {
    "spark.executor.instances": "2",
    "spark.dynamicAllocation.maxExecutors": "2",
    "spark.sql.session.timeZone": "UTC",
    # Serverless defaults to 1000 shuffle partitions -> 1000 tiny tasks/files
    # for ~2k rows a day. 8 matches our 2 executors and keeps jobs fast.
    "spark.sql.shuffle.partitions": "8",
    "spark.sql.adaptive.enabled": "true",
}

# --- Weather -----------------------------------------------------------------
# M5 doesn't say where the CA stores are, so we use Los Angeles for all four.
# That's a stated simplification (put it in the README) - weather still adds
# a realistic external signal for demand.
WEATHER_LOCATION = {
    "name": "Los Angeles, CA",
    "latitude": 34.05,
    "longitude": -118.24,
    "timezone": "America/Los_Angeles",
}
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
