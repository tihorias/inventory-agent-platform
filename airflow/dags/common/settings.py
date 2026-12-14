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

# --- Day 2: ML + agent ----------------------------------------------------------
# The ML/agent tasks run in a separate virtualenv inside the same image
# (see airflow/Dockerfile) and import code from these mounted folders.
ML_PYTHON: str = os.environ.get("ML_PYTHON", "/opt/ml-venv/bin/python")
# Day 3: training, registry and monitoring use google-cloud-aiplatform, which
# conflicts with the LangChain Gemini client, so they get their own venv.
MLOPS_PYTHON: str = os.environ.get("MLOPS_PYTHON", "/opt/mlops-venv/bin/python")
ML_CODE_DIR: str = os.environ.get("ML_CODE_DIR", "/opt/airflow/ml")
AGENT_CODE_DIR: str = os.environ.get("AGENT_CODE_DIR", "/opt/airflow/agent")
# Supply disruption scenario the nightly simulation runs under.
SUPPLY_SCENARIO: str = os.environ.get("SUPPLY_SCENARIO", "normal")
# On the very first run, simulate this many recent days so the dashboard
# has some inventory history; later runs only process new days.
INITIAL_SIM_DAYS: int = int(os.environ.get("INITIAL_SIM_DAYS", "14"))
# Never catch up more than this many days in one run.
MAX_CATCHUP_DAYS: int = int(os.environ.get("MAX_CATCHUP_DAYS", "45"))
# Cloud Run URL of the MCP server, e.g. https://inventory-mcp-xxxx.run.app/mcp
# Empty = skip the daily LLM briefing.
MCP_SERVER_URL: str = os.environ.get("MCP_SERVER_URL", "")
GEMINI_MODEL: str = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
VERTEX_LOCATION: str = os.environ.get("VERTEX_LOCATION", "global")


def ml_config() -> dict:
    """Plain-dict config handed to the ML tasks (they can't import Airflow)."""
    return {
        "project": PROJECT_ID,
        "env": ENV,
        "bq_location": BQ_LOCATION,
        "scenario": SUPPLY_SCENARIO,
        "model_dir": f"{ML_CODE_DIR}/models",
        "ml_code_dir": ML_CODE_DIR,
        "agent_code_dir": AGENT_CODE_DIR,
        "contracts_dir": os.environ.get("CONTRACTS_DIR", "/opt/airflow/spark/pipeline_lib/contracts"),
        "models_bucket": MODELS_BUCKET,
        "region": REGION,
        "serving_image": SERVING_IMAGE_URI,
        "trust_overdue": os.environ.get("TRUST_OVERDUE_ORDERS", "false").lower() == "true",
        "gap_rule": os.environ.get("GAP_RULE", "false").lower() == "true",
        "mcp_server_url": MCP_SERVER_URL,
        "gemini_model": GEMINI_MODEL,
        "vertex_location": VERTEX_LOCATION,
    }


# --- Day 3: MLOps and streaming --------------------------------------------------
# Custom prediction container registered with every model version in Vertex
# AI Model Registry (built by `make serving-image`).
SERVING_IMAGE_URI: str = os.environ.get(
    "SERVING_IMAGE_URI", f"{REGION}-docker.pkg.dev/{PROJECT_ID}/containers/lgbm-serving:latest")
# Promotion policy for the demand model.
MIN_IMPROVEMENT: float = float(os.environ.get("MODEL_MIN_IMPROVEMENT", "0.01"))
MAX_ABS_BIAS: float = float(os.environ.get("MODEL_MAX_ABS_BIAS", "0.25"))
