"""Airflow Assets shared between DAGs.

An Asset is a named piece of data (here: a BigQuery table). A task that lists
an Asset in its `outlets` emits an "asset event" when it SUCCEEDS. Another DAG
can use the Asset as its `schedule`, so it runs whenever new data lands -
"data-aware scheduling" - instead of guessing a clock time.

    daily_batch_pipeline --(updates GOLD_DAILY_SALES)--> agent DAG (Day 2)

Because the event only fires after the Spark quality gate passes, the agent can never
run on data that failed the quality gate.
"""

from __future__ import annotations

from airflow.sdk import Asset

from common.settings import DATASET_GOLD, DATASET_OPS, PROJECT_ID

GOLD_DAILY_SALES = Asset(
    name="gold_fct_daily_sales",
    # URI follows the Google provider's bigquery://project/dataset/table form.
    uri=f"bigquery://{PROJECT_ID or 'local-project'}/{DATASET_GOLD}/fct_daily_sales",
)

# Emitted by inventory_agent_pipeline after forecasts, the inventory
# simulation and the DQN decisions for a day are written and checked. The
# Day 3 retraining / drift DAGs and the dashboard cache refresh listen to it.
INVENTORY_DECISIONS = Asset(
    name="gold_reorder_recommendations",
    uri=f"bigquery://{PROJECT_ID or 'local-project'}/{DATASET_GOLD}/reorder_recommendations",
)

# Emitted when a bulk historical range has been loaded into gold.
GOLD_HISTORY = Asset(
    name="gold_fct_daily_sales_history",
    uri=f"bigquery://{PROJECT_ID or 'local-project'}/{DATASET_GOLD}/fct_daily_sales_history",
)

# Emitted by model_monitoring when forecast accuracy or the data has drifted
# past its threshold. The training DAG listens to it: drift -> retrain now.
MODEL_DRIFT = Asset(
    name="model_drift_alert",
    uri=f"bigquery://{PROJECT_ID or 'local-project'}/{DATASET_OPS}/drift_metrics",
)

# Emitted by demand_model_training when a new model becomes the champion.
MODEL_PROMOTED = Asset(
    name="lgbm_demand_champion",
    uri=f"gs://{PROJECT_ID or 'local-project'}-models/lgbm_demand/champion.json",
)
