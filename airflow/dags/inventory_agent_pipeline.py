"""
inventory_agent_pipeline
========================

The "AI side" of the platform. It runs automatically whenever
daily_batch_pipeline publishes a day of checked gold data (data-aware
scheduling on the GOLD_DAILY_SALES Asset):

    resolve_dates ──> forecast_demand ──> simulate_and_decide ──> check_outputs
                      (LightGBM, 28d)     (inventory sim + DQN)        │
                                                                        v
                                         daily_briefing  <──────  publish_decisions
                                  (LangGraph agent + Gemini, calling the
                                   MCP tools on Cloud Run)

Two kinds of tasks:

* Normal Airflow tasks (resolve_dates, check_outputs, publish_decisions) run
  in Airflow's own Python.
* ML/agent tasks (@task.external_python) run in /opt/ml-venv, a separate
  virtualenv with LightGBM, LangGraph and the MCP client, so those libraries
  can't conflict with Airflow's pinned dependencies.

Idempotent like the batch DAG: each day's partitions are replaced, so retries
and re-runs are safe. Days are processed strictly in date order because each
day's stock starts from the previous day's closing stock.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pendulum
from airflow.sdk import dag, get_current_context, task

try:  # Airflow 3 task SDK location
    from airflow.sdk.exceptions import AirflowSkipException
except ImportError:
    from airflow.exceptions import AirflowSkipException

from common.assets import GOLD_DAILY_SALES, INVENTORY_DECISIONS
from common.settings import (
    BQ_LOCATION, DATASET_GOLD, DATASET_OPS, INITIAL_SIM_DAYS, MAX_CATCHUP_DAYS, ML_PYTHON,
    PROJECT_ID, ml_config,
)

log = logging.getLogger(__name__)


@dag(
    dag_id="inventory_agent_pipeline",
    schedule=[GOLD_DAILY_SALES],  # run when fresh, quality-checked gold data lands
    start_date=pendulum.datetime(2026, 10, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,            # days must be processed in order
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["ml", "agent", "dqn", "mcp", "gold"],
    params={"m5_date": None, "rebuild_days": None},
    doc_md=__doc__,
)
def inventory_agent_pipeline():

    # -------------------------------------------------------------------------
    # 1. Which business days to process?
    # -------------------------------------------------------------------------
    @task
    def resolve_dates() -> list[str]:
        """Work out the list of M5 dates to (re)process, oldest first.

        target: the newest date announced by the batch DAG's asset events
                (or `m5_date` when triggered by hand).
        start:  the day after the last simulated day, so missed days are
                caught up in order. On the first ever run, the last
                INITIAL_SIM_DAYS days are simulated to build some history.
        Manual `rebuild_days=N` re-simulates the last N days from scratch.
        """
        from google.cloud import bigquery

        ctx = get_current_context()
        params = ctx["params"]
        event_dates = []
        for events in (ctx.get("triggering_asset_events") or {}).values():
            event_dates += [e.extra.get("m5_date") for e in events if e.extra.get("m5_date")]
        target_s = params.get("m5_date") or (max(event_dates) if event_dates else None)

        client = bigquery.Client(project=PROJECT_ID, location=BQ_LOCATION)
        fct = f"`{PROJECT_ID}.{DATASET_GOLD}.fct_daily_sales`"
        if not target_s:  # manual run without a date: use the latest gold day
            target_s = str(next(iter(client.query(f"SELECT MAX(sale_date) d FROM {fct}").result())).d)
        target = date.fromisoformat(target_s)

        last = next(iter(client.query(
            f"SELECT MAX(as_of_date) d FROM `{PROJECT_ID}.{DATASET_GOLD}.inventory_position` "
            "WHERE as_of_date <= @t",
            job_config=bigquery.QueryJobConfig(query_parameters=[
                bigquery.ScalarQueryParameter("t", "DATE", target)]),
        ).result())).d

        if params.get("rebuild_days"):
            start = target - timedelta(days=int(params["rebuild_days"]) - 1)
        elif last is None:
            start = target - timedelta(days=INITIAL_SIM_DAYS - 1)
        elif last >= target:
            start = target  # re-run of an already processed day: redo just that day
        else:
            start = last + timedelta(days=1)
        start = max(start, target - timedelta(days=MAX_CATCHUP_DAYS - 1))

        # Only days that actually have gold sales (a gap simply re-seeds stock).
        rows = client.query(
            f"SELECT DISTINCT sale_date d FROM {fct} WHERE sale_date BETWEEN @s AND @t ORDER BY d",
            job_config=bigquery.QueryJobConfig(query_parameters=[
                bigquery.ScalarQueryParameter("s", "DATE", start),
                bigquery.ScalarQueryParameter("t", "DATE", target)]),
        ).result()
        dates = [r.d.isoformat() for r in rows]
        if not dates:
            raise AirflowSkipException(f"No gold sales between {start} and {target}")
        log.info("Processing %d day(s): %s .. %s (last simulated: %s)", len(dates), dates[0], dates[-1], last)
        return dates

    # -------------------------------------------------------------------------
    # 2. 28-day demand forecasts (ML virtualenv)
    # -------------------------------------------------------------------------
    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def forecast_demand(dates: list[str], cfg: dict) -> list[dict]:
        """LightGBM + benchmark methods, best per series by backtest WAPE."""
        import logging
        import os
        import sys

        logging.basicConfig(level=logging.INFO)
        os.environ.setdefault("CONTRACTS_DIR", cfg["contracts_dir"])
        sys.path.insert(0, cfg["ml_code_dir"])
        from inventory_ml.jobs import run_forecasts

        return run_forecasts(dates, cfg)

    # -------------------------------------------------------------------------
    # 3. Inventory simulation + DQN reorder decisions (ML virtualenv)
    # -------------------------------------------------------------------------
    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def simulate_and_decide(dates: list[str], cfg: dict) -> list[dict]:
        """Receive deliveries, sell actual demand, run the DQN, place orders."""
        import logging
        import os
        import sys

        logging.basicConfig(level=logging.INFO)
        os.environ.setdefault("CONTRACTS_DIR", cfg["contracts_dir"])
        sys.path.insert(0, cfg["ml_code_dir"])
        from inventory_ml.jobs import run_replenishment

        return run_replenishment(dates, cfg)

    # -------------------------------------------------------------------------
    # 4. Output checks -> ops.dq_results (same table as the Spark quality gate)
    # -------------------------------------------------------------------------
    @task
    def check_outputs(dates: list[str], sim_summary: list[dict]) -> dict:
        """Cheap SQL checks on the agent-side tables. A failure stops the run
        before the decisions are announced to downstream consumers."""
        from google.cloud import bigquery

        client = bigquery.Client(project=PROJECT_ID, location=BQ_LOCATION)
        g = lambda t: f"`{PROJECT_ID}.{DATASET_GOLD}.{t}`"  # noqa: E731
        checks_sql = f"""
            WITH d AS (SELECT @d AS day),
            series AS (SELECT COUNT(*) n FROM {g('fct_daily_sales')} WHERE sale_date = @d),
            pos AS (SELECT COUNT(*) n, COUNTIF(on_hand_end < 0 OR inventory_position < 0) neg,
                           COUNTIF(sold_units > demand_units) oversold
                    FROM {g('inventory_position')} WHERE as_of_date = @d),
            rec AS (SELECT COUNT(*) n, COUNTIF(order_units < 0) bad
                    FROM {g('reorder_recommendations')} WHERE as_of_date = @d),
            fc AS (SELECT COUNT(*) n, COUNTIF(forecast_units < 0 OR forecast_units IS NULL) bad
                   FROM {g('demand_forecast')} WHERE as_of_date = @d)
            SELECT 'agent_positions_complete' check_name, 'inventory_position' table_name,
                   ABS((SELECT n FROM pos) - (SELECT n FROM series)) failed_rows UNION ALL
            SELECT 'agent_no_negative_stock', 'inventory_position', (SELECT neg FROM pos) UNION ALL
            SELECT 'agent_sold_le_demand', 'inventory_position', (SELECT oversold FROM pos) UNION ALL
            SELECT 'agent_decisions_complete', 'reorder_recommendations',
                   ABS((SELECT n FROM rec) - (SELECT n FROM series)) UNION ALL
            SELECT 'agent_valid_order_units', 'reorder_recommendations', (SELECT bad FROM rec) UNION ALL
            SELECT 'agent_forecast_28_days', 'demand_forecast',
                   ABS((SELECT n FROM fc) - 28 * (SELECT n FROM series)) UNION ALL
            SELECT 'agent_valid_forecasts', 'demand_forecast', (SELECT bad FROM fc)
        """
        ops = f"`{PROJECT_ID}.{DATASET_OPS}.dq_results`"
        # Asset-triggered runs have no logical date in Airflow 3; run_after is
        # always set (when the run was due to start).
        ctx = get_current_context()
        run_ds = (ctx.get("logical_date") or ctx["dag_run"].run_after).date().isoformat()
        failed = []
        for d in dates:
            params = [bigquery.ScalarQueryParameter("d", "DATE", date.fromisoformat(d))]
            rows = list(client.query(checks_sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result())
            # Replace this day's agent checks (idempotent), keep the Spark ones.
            client.query(f"DELETE FROM {ops} WHERE m5_date = @d AND STARTS_WITH(check_name, 'agent_')",
                         job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
            client.query(
                f"""INSERT INTO {ops} (m5_date, airflow_run_date, check_name, table_name, status,
                                       failed_rows, details, checked_at)
                    SELECT @d, @run, c.check_name, c.table_name, IF(c.failed_rows = 0, 'PASS', 'FAIL'),
                           c.failed_rows, NULL, CURRENT_TIMESTAMP()
                    FROM UNNEST(@checks) c""",
                job_config=bigquery.QueryJobConfig(query_parameters=params + [
                    bigquery.ScalarQueryParameter("run", "DATE", date.fromisoformat(run_ds)),
                    bigquery.ArrayQueryParameter("checks", "STRUCT", [
                        bigquery.StructQueryParameter(
                            None,
                            bigquery.ScalarQueryParameter("check_name", "STRING", r.check_name),
                            bigquery.ScalarQueryParameter("table_name", "STRING", r.table_name),
                            bigquery.ScalarQueryParameter("failed_rows", "INT64", int(r.failed_rows or 0)),
                        ) for r in rows]),
                ]),
            ).result()
            failed += [f"{d}:{r.check_name}" for r in rows if (r.failed_rows or 0) > 0]
        if failed:
            raise ValueError(f"Agent output checks failed: {failed}")
        latest = sim_summary[-1] if sim_summary else {}
        log.info("All agent output checks passed for %d day(s). Latest: %s", len(dates), latest)
        return latest

    # -------------------------------------------------------------------------
    # 5. Announce the new decisions (Asset event for Day 3 DAGs / dashboard)
    # -------------------------------------------------------------------------
    @task(outlets=[INVENTORY_DECISIONS])
    def publish_decisions(dates: list[str], latest: dict) -> str:
        ctx = get_current_context()
        ctx["outlet_events"][INVENTORY_DECISIONS].extra = {
            "m5_date": dates[-1], "dates": dates, "days_processed": len(dates),
            "fill_rate": latest.get("fill_rate"), "orders": latest.get("orders"),
        }
        return dates[-1]

    # -------------------------------------------------------------------------
    # 6. Daily briefing written by the LangGraph agent via MCP (ML virtualenv)
    # -------------------------------------------------------------------------
    @task.external_python(python=ML_PYTHON, expect_airflow=False, retries=0)
    def daily_briefing(as_of: str, cfg: dict) -> dict:
        """The agent calls the MCP tools on Cloud Run exactly like a user's
        question would, and its briefing is stored in ops.agent_briefings.
        Best effort: an LLM hiccup must not fail the data pipeline."""
        import asyncio
        import logging
        import os
        import sys
        from datetime import date, datetime, timezone

        logging.basicConfig(level=logging.INFO)
        if not cfg["mcp_server_url"]:
            return {"status": "skipped", "reason": "MCP_SERVER_URL not set"}
        os.environ.update({"MCP_SERVER_URL": cfg["mcp_server_url"], "GCP_PROJECT_ID": cfg["project"],
                           "GEMINI_MODEL": cfg["gemini_model"], "VERTEX_LOCATION": cfg["vertex_location"],
                           "CONTRACTS_DIR": cfg["contracts_dir"]})
        sys.path[:0] = [cfg["ml_code_dir"], cfg["agent_code_dir"]]
        import pandas as pd
        from inventory_agent.config import AgentConfig
        from inventory_agent.runner import daily_briefing as run_briefing
        from inventory_ml.warehouse import Warehouse

        agent_cfg = AgentConfig()
        try:
            result = asyncio.run(run_briefing(agent_cfg))
            row = {"status": "ok", "briefing": result.answer, "tools_used": ",".join(result.tools_used),
                   "tool_calls": len(result.tool_calls), "latency_seconds": result.latency_seconds}
        except Exception as exc:  # recorded, not raised
            logging.exception("Briefing failed")
            row = {"status": "error", "briefing": f"{type(exc).__name__}: {exc}"[:2000], "tools_used": "",
                   "tool_calls": 0, "latency_seconds": 0.0}
        day = date.fromisoformat(as_of)
        Warehouse(cfg["project"], cfg["env"], cfg["bq_location"]).write_partition(
            pd.DataFrame([{"as_of_date": day, "generated_at": datetime.now(timezone.utc),
                           "model": agent_cfg.model, **row}]),
            "ops", "agent_briefings", day)
        return {"status": row["status"], "tools_used": row["tools_used"]}

    # -------------------------------------------------------------------------
    # Wiring
    # -------------------------------------------------------------------------
    cfg = ml_config()
    dates = resolve_dates()
    forecasts = forecast_demand(dates, cfg)
    sim = simulate_and_decide(dates, cfg)
    forecasts >> sim
    latest = check_outputs(dates, sim)
    as_of = publish_decisions(dates, latest)
    daily_briefing(as_of, cfg)


inventory_agent_pipeline()
