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

from common.settings import DATASET_GOLD, PROJECT_ID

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
