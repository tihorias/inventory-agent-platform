"""
model_monitoring
================

Runs after every inventory_agent_pipeline run (Asset-triggered). For each
newly completed business day it measures:

  forecast accuracy   the forecasts made 1..28 days before that day vs what
                      actually sold -> ops.forecast_accuracy (by horizon)
  performance drift   last 7 days' 1-7-day-ahead WAPE vs the WAPE the
                      champion achieved on its holdout
  data drift          PSI of last 7 days' units and prices vs the champion's
                      training snapshot
                      -> ops.drift_metrics, and Cloud Monitoring custom
                         metrics that an alert policy (Terraform) emails on

    monitor ──> maybe_trigger_retraining  (Asset MODEL_DRIFT on ALERT, with a
                                           3-day cooldown so one bad week
                                           doesn't retrain every night)
"""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow.sdk import dag, get_current_context, task

try:
    from airflow.sdk.exceptions import AirflowSkipException
except ImportError:
    from airflow.exceptions import AirflowSkipException

from common.assets import INVENTORY_DECISIONS, MODEL_DRIFT
from common.settings import MLOPS_PYTHON, ml_config


@dag(
    dag_id="model_monitoring",
    schedule=[INVENTORY_DECISIONS],
    start_date=pendulum.datetime(2026, 12, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "ml-platform", "retries": 1, "retry_delay": timedelta(minutes=2)},
    params={"days": None},
    tags=["ml", "mlops", "monitoring", "drift"],
    doc_md=__doc__,
)
def model_monitoring():

    @task
    def resolve_days() -> list[str]:
        """Days announced by the agent pipeline (or {"days": [...]} by hand)."""
        ctx = get_current_context()
        if ctx["params"].get("days"):
            return sorted(ctx["params"]["days"])
        days = []
        for events in (ctx.get("triggering_asset_events") or {}).values():
            for e in events:
                days += e.extra.get("dates") or ([e.extra["m5_date"]] if e.extra.get("m5_date") else [])
        if not days:
            raise AirflowSkipException("No days to monitor")
        return sorted(set(days))

    @task.external_python(python=MLOPS_PYTHON, expect_airflow=False)
    def monitor(cfg: dict, days: list[str]) -> dict:
        import logging
        import os
        import sys

        logging.basicConfig(level=logging.INFO)
        os.environ.setdefault("CONTRACTS_DIR", cfg["contracts_dir"])
        sys.path.insert(0, cfg["ml_code_dir"])
        from inventory_ml.mlops import monitor_days, recently_trained

        result = monitor_days(cfg, days)
        result["cooldown"] = recently_trained(cfg)
        return result

    @task(outlets=[MODEL_DRIFT])
    def maybe_trigger_retraining(result: dict) -> None:
        if result["status"] != "ALERT":
            raise AirflowSkipException(f"Drift status {result['status']}: no retraining needed")
        if result["cooldown"]:
            raise AirflowSkipException("Drift ALERT, but a model was evaluated in the last 3 days")
        get_current_context()["outlet_events"][MODEL_DRIFT].extra = result

    maybe_trigger_retraining(monitor(ml_config(), resolve_days()))


model_monitoring()
