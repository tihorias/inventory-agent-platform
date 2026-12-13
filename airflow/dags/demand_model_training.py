"""
demand_model_training
=====================

Champion / challenger retraining for the LightGBM demand model.

Runs every Monday 06:00 UTC, AND immediately when model_monitoring raises a
drift alert or a historical load finishes (Airflow AssetOrTimeSchedule).

    bootstrap_registry ─> train_challenger ─┐
                     └──> (cutoff) ─────────┴─> evaluate_champion ─> decide_and_register ─> publish_champion

  train_challenger    fit on all gold history except the last 28 days,
                      score a recursive 28-day forecast on those 28 days
  evaluate_champion   score the CURRENT production model on the same days
  decide_and_register promote only if WAPE improves by >= 1% and bias is
                      within ±25%; log a Vertex AI Experiments run; upload the
                      version to Vertex AI Model Registry (alias "challenger",
                      or "champion" if promoted); move the GCS champion
                      pointer; write ops.model_evaluations
  publish_champion    Asset event when the champion changed

The nightly forecast task reads the champion pointer, so a promotion takes
effect on the next run with no deploy step.
"""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow.sdk import dag, get_current_context, task
from airflow.timetables.assets import AssetOrTimeSchedule
from airflow.timetables.trigger import CronTriggerTimetable

try:
    from airflow.sdk.exceptions import AirflowSkipException
except ImportError:
    from airflow.exceptions import AirflowSkipException

from common.assets import GOLD_HISTORY, MODEL_DRIFT, MODEL_PROMOTED
from common.settings import MAX_ABS_BIAS, MIN_IMPROVEMENT, MLOPS_PYTHON, ml_config


@dag(
    dag_id="demand_model_training",
    schedule=AssetOrTimeSchedule(
        timetable=CronTriggerTimetable("0 6 * * 1", timezone="UTC"),
        assets=(MODEL_DRIFT | GOLD_HISTORY),
    ),
    start_date=pendulum.datetime(2026, 12, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "ml-platform", "retries": 1, "retry_delay": timedelta(minutes=3)},
    tags=["ml", "mlops", "training", "vertex-ai"],
    doc_md=__doc__,
)
def demand_model_training():

    @task.external_python(python=MLOPS_PYTHON, expect_airflow=False)
    def bootstrap_registry(cfg: dict) -> dict:
        import logging
        import os
        import sys

        logging.basicConfig(level=logging.INFO)
        os.environ.setdefault("CONTRACTS_DIR", cfg["contracts_dir"])
        sys.path.insert(0, cfg["ml_code_dir"])
        from inventory_ml.mlops import bootstrap_registry as run

        return run(cfg)

    @task.external_python(python=MLOPS_PYTHON, expect_airflow=False)
    def train_challenger(cfg: dict, _boot: dict) -> dict:
        import logging
        import os
        import sys

        logging.basicConfig(level=logging.INFO)
        os.environ.setdefault("CONTRACTS_DIR", cfg["contracts_dir"])
        sys.path.insert(0, cfg["ml_code_dir"])
        from inventory_ml.mlops import train_challenger as run

        return run(cfg)

    @task.external_python(python=MLOPS_PYTHON, expect_airflow=False)
    def evaluate_champion(cfg: dict, challenger: dict) -> dict:
        import logging
        import os
        import sys

        logging.basicConfig(level=logging.INFO)
        os.environ.setdefault("CONTRACTS_DIR", cfg["contracts_dir"])
        sys.path.insert(0, cfg["ml_code_dir"])
        from inventory_ml.mlops import evaluate_champion as run

        return run(cfg, challenger["cutoff"])

    @task.external_python(python=MLOPS_PYTHON, expect_airflow=False)
    def decide_and_register(cfg: dict, challenger: dict, champion: dict) -> dict:
        import logging
        import os
        import sys

        logging.basicConfig(level=logging.INFO)
        os.environ.setdefault("CONTRACTS_DIR", cfg["contracts_dir"])
        sys.path.insert(0, cfg["ml_code_dir"])
        from inventory_ml.mlops import decide_and_register as run

        result = run(cfg, challenger, champion)
        logging.info("Decision: %s", result)
        return result

    @task(outlets=[MODEL_PROMOTED])
    def publish_champion(decision: dict) -> None:
        if not decision["promoted"]:
            raise AirflowSkipException(f"Champion unchanged: {decision['reason']}")
        get_current_context()["outlet_events"][MODEL_PROMOTED].extra = decision

    cfg = {**ml_config(), "min_improvement": MIN_IMPROVEMENT, "max_abs_bias": MAX_ABS_BIAS}
    boot = bootstrap_registry(cfg)
    challenger = train_challenger(cfg, boot)
    champion = evaluate_champion(cfg, challenger)
    publish_champion(decide_and_register(cfg, challenger, champion))


demand_model_training()
