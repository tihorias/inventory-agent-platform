"""DAG integrity tests: catch broken DAGs BEFORE they reach Airflow.

A DAG with an import error simply disappears from the Airflow UI, which is
easy to miss. These tests load every DAG file the way Airflow does and fail
on any error. They also enforce team conventions (tags, retries).

Run inside the Airflow image (it has Airflow installed):
    docker compose run --rm airflow-cli "pytest /opt/airflow/tests -q"
"""

import os
from pathlib import Path

import pytest

# Settings read env vars at import time; give them harmless values.
os.environ.setdefault("GCP_PROJECT_ID", "test-project")
os.environ.setdefault("PIPELINE_ENV", "dev")

# DagBag's import path differs across Airflow 3.x releases.
try:
    from airflow.dag_processing.dagbag import DagBag
except ImportError:  # older 3.x
    from airflow.models.dagbag import DagBag

DAGS_DIR = Path(os.environ.get("AIRFLOW_DAGS_DIR", "/opt/airflow/dags"))


@pytest.fixture(scope="module")
def dagbag():
    # Example DAGs are excluded by AIRFLOW__CORE__LOAD_EXAMPLES=false
    # (set in docker-compose.yml), not by a constructor argument in Airflow 3.3.
    return DagBag(dag_folder=str(DAGS_DIR))


def test_no_import_errors(dagbag):
    assert dagbag.import_errors == {}, f"DAG import errors: {dagbag.import_errors}"


def test_expected_dags_present(dagbag):
    assert {"daily_batch_pipeline", "inventory_agent_pipeline", "history_backfill",
            "demand_model_training", "model_monitoring"} <= set(dagbag.dag_ids)


def test_every_dag_has_tags(dagbag):
    for dag_id, dag in dagbag.dags.items():
        assert dag.tags, f"{dag_id} has no tags"


def test_every_task_retries(dagbag):
    # Exceptions: the quality gate (a failed check must not be retried away)
    # and the best-effort LLM briefing deliberately use retries=0.
    allowed_no_retry = {"spark_quality_gate", "daily_briefing", "spark_history_load"}
    for dag_id, dag in dagbag.dags.items():
        for task in dag.tasks:
            if task.task_id in allowed_no_retry:
                continue
            assert task.retries >= 1, f"{dag_id}.{task.task_id} has no retries"


def test_batch_pipeline_shape(dagbag):
    dag = dagbag.get_dag("daily_batch_pipeline")
    # The quality gate must sit directly before the asset publish.
    assert "spark_quality_gate" in dag.get_task("publish_gold_asset").upstream_task_ids
    # Spark only starts after bronze is loaded AND the code is synced.
    assert {"load_sales_to_bronze", "fetch_weather_to_bronze", "sync_spark_code"} <= (
        dag.get_task("spark_transform").upstream_task_ids
    )
    # One run at a time (runs share the gold dimension tables).
    assert dag.max_active_runs == 1


def test_spark_batches_are_configured(dagbag):
    dag = dagbag.get_dag("daily_batch_pipeline")
    for task_id, job in [("spark_transform", "transform_daily.py"), ("spark_quality_gate", "quality_gate.py")]:
        batch = dag.get_task(task_id).batch
        assert batch["pyspark_batch"]["main_python_file_uri"].endswith(f"/jobs/{job}")
        assert batch["pyspark_batch"]["python_file_uris"][0].endswith("/pipeline_lib.zip")
        execution = batch["environment_config"]["execution_config"]
        assert execution["service_account"].startswith("spark-runner@")
        assert execution["subnetwork_uri"].endswith("/subnetworks/spark-subnet")


def test_agent_pipeline_shape(dagbag):
    dag = dagbag.get_dag("inventory_agent_pipeline")
    order = ["resolve_dates", "forecast_demand", "simulate_and_decide", "check_outputs",
             "publish_decisions", "daily_briefing"]
    assert set(order) == set(dag.task_ids)
    for upstream, downstream in zip(order, order[1:]):
        assert downstream in dag.get_task(upstream).downstream_task_ids
    assert dag.max_active_runs == 1  # days must run in order


def test_agent_pipeline_is_data_aware(dagbag):
    """It must be triggered by the gold asset, not by a clock."""
    dag = dagbag.get_dag("inventory_agent_pipeline")
    assert "gold_fct_daily_sales" in str(dag.timetable.asset_condition)


def test_training_runs_on_drift_staleness_or_history(dagbag):
    dag = dagbag.get_dag("demand_model_training")
    text = str(dag.timetable.asset_condition)
    assert "model_drift_alert" in text and "gold_fct_daily_sales_history" in text
    # No cron: "weekly" is decided by model_monitoring from the model's age.
    assert "Cron" not in type(dag.timetable).__name__
    order = ["bootstrap_registry", "train_challenger", "evaluate_champion", "decide_and_register",
             "publish_champion"]
    for upstream, downstream in zip(order, order[1:]):
        assert downstream in dag.get_task(upstream).downstream_task_ids


def test_monitoring_follows_decisions(dagbag):
    dag = dagbag.get_dag("model_monitoring")
    assert "gold_reorder_recommendations" in str(dag.timetable.asset_condition)


def test_history_backfill_is_manual(dagbag):
    dag = dagbag.get_dag("history_backfill")
    assert type(dag.timetable).__name__ == "NullTimetable"  # schedule=None
