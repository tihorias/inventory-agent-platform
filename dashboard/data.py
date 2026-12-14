"""Everything the dashboard reads, as plain JSON-ready dicts.

Two implementations with the same methods:

  BigQueryData  the real thing: gold and ops tables in BigQuery (read-only
                service account). Results are cached for a few minutes,
                because the data changes once a day and every page view
                would otherwise re-run the same queries.
  FakeData      (fake.py) a small made-up world for local development,
                tests and screenshots, no cloud needed.

Pick with DASHBOARD_DATA=bigquery (default on Cloud Run) or fake.

Every query filters on a partition column (sale_date, as_of_date, ...), so
each page view scans a few MB, not whole tables.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import date, datetime
from decimal import Decimal
from functools import wraps

# The warehouse changes once per simulated day, so an hour is fresh enough;
# /api/warm (Cloud Scheduler, every 10 min) refreshes it before a visitor has to.
CACHE_SECONDS = int(os.environ.get("DASHBOARD_CACHE_SECONDS", 3600))

ACTION_LABELS = ["Do nothing", "Small domestic order", "Medium domestic order", "Large domestic order",
                 "Small offshore order", "Medium offshore order", "Large offshore order"]
PIPELINES = ["daily_batch_pipeline", "inventory_agent_pipeline", "model_monitoring",
             "demand_model_training", "history_backfill"]


def jsonable(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def cached(fn):
    """Per-process TTL cache keyed by the method's arguments."""
    store: dict = {}
    lock = threading.Lock()

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        key = (args, tuple(sorted(kwargs.items())))
        now = time.time()
        with lock:
            hit = store.get(key)
            if hit and now - hit[0] < CACHE_SECONDS:
                return hit[1]
        value = fn(self, *args, **kwargs)
        with lock:
            store[key] = (now, value)
            if len(store) > 500:  # product pages: keep memory bounded
                for k in sorted(store, key=lambda k: store[k][0])[:250]:
                    store.pop(k, None)
        return value

    return wrapper


def parse_q_values(text: str | None) -> list[float] | None:
    if not text:
        return None
    try:
        return [float(v) for v in str(text).strip("[]").split(",")]
    except ValueError:
        return None


def worst_status(statuses) -> str:
    statuses = list(statuses)
    if not statuses:
        return "UNKNOWN"
    return "ALERT" if "ALERT" in statuses else "WARN" if "WARN" in statuses else "OK"


class BigQueryData:
    """Read-only access to `{env}_gold` and `{env}_ops`."""

    def __init__(self, project: str | None = None, env: str | None = None, location: str | None = None):
        from google.cloud import bigquery

        self.project = project or os.environ["GCP_PROJECT_ID"]
        self.env = env or os.environ.get("PIPELINE_ENV", "dev")
        self._bq = bigquery
        self.client = bigquery.Client(project=self.project,
                                      location=location or os.environ.get("BQ_LOCATION", "US"))

    # ------------------------------------------------------------------ helpers
    def t(self, layer: str, table: str) -> str:
        return f"`{self.project}.{self.env}_{layer}.{table}`"

    def q(self, sql: str, **params) -> list[dict]:
        bq = self._bq
        qp = []
        for k, v in params.items():
            kind = ("DATE" if isinstance(v, date) and not isinstance(v, datetime) else
                    "INT64" if isinstance(v, int) and not isinstance(v, bool) else "STRING")
            qp.append(bq.ScalarQueryParameter(k, kind, v))
        rows = self.client.query(sql, job_config=bq.QueryJobConfig(query_parameters=qp)).result()
        return [jsonable(dict(r.items())) for r in rows]

    def safe(self, sql: str, **params) -> list[dict]:
        """Tables added in later days may be empty or missing in an older env."""
        try:
            return self.q(sql, **params)
        except Exception:  # noqa: BLE001 - a missing optional table shouldn't break a page
            return []

    def _latest(self) -> date | None:
        rows = self.q(f"SELECT MAX(sale_date) AS d FROM {self.t('gold', 'fct_daily_sales')} "
                      "WHERE sale_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 20 YEAR)")
        return date.fromisoformat(rows[0]["d"]) if rows and rows[0]["d"] else None

    # ------------------------------------------------------------------ meta
    @cached
    def meta(self) -> dict:
        latest = self._latest()
        stores = [r["store_id"] for r in self.q(f"SELECT store_id FROM {self.t('gold', 'dim_store')} ORDER BY 1")]
        champion = self.safe(f"""
            SELECT version, evaluated_at FROM {self.t('ops', 'model_evaluations')}
            WHERE role = 'challenger' AND promoted ORDER BY evaluated_at DESC LIMIT 1""")
        return {"as_of": latest.isoformat() if latest else None, "stores": stores,
                "champion": champion[0]["version"] if champion else "v1", "env": self.env}

    # ------------------------------------------------------------------ overview
    @cached
    def overview(self) -> dict:
        latest = self._latest()
        if latest is None:
            return {"as_of": None}
        store_days = self.q(f"""
            SELECT sale_date, store_id, total_units, total_revenue, is_event_day
            FROM {self.t('gold', 'agg_daily_store_sales')}
            WHERE sale_date > DATE_SUB(@d, INTERVAL 90 DAY) AND sale_date <= @d
            ORDER BY sale_date, store_id""", d=latest)
        inventory = self.safe(f"""
            SELECT as_of_date, store_id, SUM(demand_units) AS demand, SUM(sold_units) AS sold,
                   SUM(lost_sales_units) AS lost, COUNTIF(is_stockout) AS stockouts,
                   SUM(on_hand_end) AS on_hand, COUNT(*) AS items
            FROM {self.t('gold', 'inventory_position')}
            WHERE as_of_date > DATE_SUB(@d, INTERVAL 45 DAY)
            GROUP BY 1, 2 ORDER BY 1, 2""", d=latest)
        decisions = self.safe(f"""
            SELECT as_of_date, supplier, COUNTIF(order_units > 0) AS orders, SUM(order_units) AS units,
                   COUNTIF(guard_changed) AS guard_changed, COUNTIF(overstock_rule) AS overstock
            FROM {self.t('gold', 'reorder_recommendations')}
            WHERE as_of_date > DATE_SUB(@d, INTERVAL 45 DAY)
            GROUP BY 1, 2 ORDER BY 1, 2""", d=latest)
        alerts = self.safe(f"""
            WITH day AS (SELECT MAX(as_of_date) AS d FROM {self.t('gold', 'reorder_recommendations')}
                         WHERE as_of_date > DATE_SUB(@d, INTERVAL 30 DAY))
            SELECT r.store_id, r.item_id, r.action, r.supplier, r.order_units, r.guard_changed,
                   r.overstock_rule, p.on_hand_end, p.on_order_units, p.days_of_cover, p.avg_daily_forecast,
                   p.is_stockout
            FROM {self.t('gold', 'reorder_recommendations')} r
            JOIN {self.t('gold', 'inventory_position')} p
              ON p.as_of_date = r.as_of_date AND p.store_id = r.store_id AND p.item_id = r.item_id
            WHERE r.as_of_date = (SELECT d FROM day) AND p.as_of_date = (SELECT d FROM day)
              AND r.order_units > 0
            ORDER BY p.days_of_cover, r.order_units DESC LIMIT 15""", d=latest)
        briefing = self.safe(f"""
            SELECT as_of_date, generated_at, briefing, tools_used, status
            FROM {self.t('ops', 'agent_briefings')}
            WHERE as_of_date > DATE_SUB(@d, INTERVAL 30 DAY)
            ORDER BY as_of_date DESC, generated_at DESC LIMIT 1""", d=latest)
        dq = self.safe(f"""
            SELECT status, COUNT(*) AS n FROM {self.t('ops', 'dq_results')}
            WHERE m5_date = @d GROUP BY 1""", d=latest)
        drift = self.safe(f"""
            SELECT status FROM {self.t('ops', 'drift_metrics')}
            WHERE as_of_date = (SELECT MAX(as_of_date) FROM {self.t('ops', 'drift_metrics')}
                                WHERE as_of_date > DATE_SUB(@d, INTERVAL 60 DAY))""", d=latest)
        live = self.safe(f"""
            SELECT sale_date, store_id, SUM(units) AS units, SUM(transactions) AS transactions,
                   ROUND(SUM(revenue), 2) AS revenue, MAX(last_sale_local) AS last_sale_local
            FROM {self.t('gold', 'live_sales')}
            WHERE sale_date = (SELECT MAX(sale_date) FROM {self.t('gold', 'live_sales')})
            GROUP BY 1, 2 ORDER BY 2""")
        return {"as_of": latest.isoformat(), "store_days": store_days, "inventory": inventory,
                "decisions": decisions, "alerts": alerts, "briefing": briefing[0] if briefing else None,
                "dq": {r["status"]: r["n"] for r in dq}, "drift_status": worst_status(r["status"] for r in drift),
                "live": live}

    # ------------------------------------------------------------------ products
    @cached
    def items(self, store_id: str) -> list[dict]:
        latest = self._latest()
        return self.q(f"""
            SELECT item_id, ANY_VALUE(dept_id) AS dept_id, ROUND(AVG(units), 2) AS avg_units,
                   ROUND(SUM(revenue), 2) AS revenue_28d
            FROM {self.t('gold', 'fct_daily_sales')}
            WHERE store_id = @s AND sale_date > DATE_SUB(@d, INTERVAL 28 DAY) AND sale_date <= @d
            GROUP BY 1 ORDER BY avg_units DESC""", s=store_id, d=latest)

    @cached
    def product(self, store_id: str, item_id: str) -> dict:
        latest = self._latest()
        p = {"s": store_id, "i": item_id, "d": latest}
        sales = self.q(f"""
            SELECT sale_date, units, sell_price, is_event_day, temp_max_c
            FROM {self.t('gold', 'fct_daily_sales')}
            WHERE store_id = @s AND item_id = @i AND sale_date > DATE_SUB(@d, INTERVAL 120 DAY) AND sale_date <= @d
            ORDER BY sale_date""", **p)
        if not sales:
            raise KeyError(f"No sales for {item_id} at {store_id}")
        forecast = self.safe(f"""
            SELECT as_of_date, forecast_date, horizon_day, forecast_units, method, model_version
            FROM {self.t('gold', 'demand_forecast')}
            WHERE store_id = @s AND item_id = @i
              AND as_of_date = (SELECT MAX(as_of_date) FROM {self.t('gold', 'demand_forecast')}
                                WHERE as_of_date > DATE_SUB(@d, INTERVAL 30 DAY))
            ORDER BY forecast_date""", **p)
        inventory = self.safe(f"""
            SELECT as_of_date, on_hand_start, received_units, demand_units, sold_units, lost_sales_units,
                   on_hand_end, on_order_units, overdue_units, avg_daily_forecast, days_of_cover, is_stockout
            FROM {self.t('gold', 'inventory_position')}
            WHERE store_id = @s AND item_id = @i AND as_of_date > DATE_SUB(@d, INTERVAL 45 DAY)
            ORDER BY as_of_date""", **p)
        decisions = self.safe(f"""
            SELECT as_of_date, action, supplier, order_units, network_action, guard_changed, overstock_rule,
                   guard_reasons, baseline_action, baseline_units, on_hand, on_order, q_values, model_version
            FROM {self.t('gold', 'reorder_recommendations')}
            WHERE store_id = @s AND item_id = @i AND as_of_date > DATE_SUB(@d, INTERVAL 45 DAY)
            ORDER BY as_of_date""", **p)
        for d in decisions:
            d["q_values"] = parse_q_values(d.get("q_values"))
        selection = self.safe(f"""
            SELECT method, wape_lightgbm, wape_weekday_profile, wape_moving_average
            FROM {self.t('ops', 'forecast_selection')}
            WHERE store_id = @s AND item_id = @i AND as_of_date > DATE_SUB(@d, INTERVAL 30 DAY)
            ORDER BY as_of_date DESC LIMIT 1""", **p)
        info = self.safe(f"SELECT dept_id, cat_id, current_avg_price FROM {self.t('gold', 'dim_item')} "
                         "WHERE item_id = @i", i=item_id)
        return {"store_id": store_id, "item_id": item_id, "as_of": latest.isoformat(),
                "info": info[0] if info else {}, "sales": sales, "forecast": forecast,
                "inventory": inventory, "decisions": decisions,
                "selection": selection[0] if selection else None}

    # ------------------------------------------------------------------ models
    @cached
    def models(self) -> dict:
        evaluations = self.safe(f"""
            SELECT evaluated_at, version, role, holdout_cutoff, wape, bias, mae, wape_week1, wape_week2,
                   wape_week3, wape_week4, series, promoted, decision_reason, train_rows
            FROM {self.t('ops', 'model_evaluations')}
            WHERE evaluated_at > TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 400 DAY)
            ORDER BY evaluated_at DESC, role DESC LIMIT 30""")
        accuracy = self.safe(f"""
            SELECT as_of_date,
                   CASE WHEN horizon_day <= 7 THEN '1-7 days' WHEN horizon_day <= 14 THEN '8-14 days'
                        ELSE '15-28 days' END AS horizon,
                   SAFE_DIVIDE(SUM(abs_error), SUM(actual_units)) AS wape,
                   SAFE_DIVIDE(SUM(forecast_units) - SUM(actual_units), SUM(actual_units)) AS bias,
                   ANY_VALUE(model_version) AS model_version
            FROM {self.t('ops', 'forecast_accuracy')}
            WHERE as_of_date > DATE_SUB(CURRENT_DATE(), INTERVAL 20 YEAR)
            GROUP BY 1, 2 ORDER BY 1, 2""")
        drift = self.safe(f"""
            SELECT as_of_date, metric, value, warn_threshold, alert_threshold, status, details, model_version
            FROM {self.t('ops', 'drift_metrics')}
            WHERE as_of_date > DATE_SUB(CURRENT_DATE(), INTERVAL 20 YEAR)
            ORDER BY as_of_date, metric""")
        experiments = self.safe(f"""
            SELECT * FROM {self.t('ops', 'policy_experiments')}
            WHERE run_at > TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 400 DAY)
            QUALIFY experiment_id = FIRST_VALUE(experiment_id) OVER (ORDER BY run_at DESC)
            ORDER BY variant DESC""")
        evals = self.safe(f"""
            SELECT eval_run_id, run_at, case_id, category, passed, judge_score, latency_seconds, model, git_sha
            FROM {self.t('ops', 'agent_eval_results')}
            WHERE run_at > TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 400 DAY)
            QUALIFY eval_run_id = FIRST_VALUE(eval_run_id) OVER (ORDER BY run_at DESC)
            ORDER BY category, case_id""")
        latest_drift = [d for d in drift if drift and d["as_of_date"] == drift[-1]["as_of_date"]]
        champion = next((e for e in evaluations if e["role"] == "challenger" and e["promoted"]), None)
        return {"evaluations": evaluations, "accuracy": accuracy, "drift": drift,
                "drift_status": worst_status(d["status"] for d in latest_drift),
                "champion": champion["version"] if champion else "v1",
                "experiments": experiments, "evals": evals}

    # ------------------------------------------------------------------ pipeline runs
    @cached
    def runs(self, days: int = 14) -> dict:
        runs = self.safe(f"""
            SELECT * EXCEPT(rn) FROM (
              SELECT *, ROW_NUMBER() OVER (PARTITION BY dag_id, run_id ORDER BY recorded_at DESC) AS rn
              FROM {self.t('ops', 'pipeline_runs')}
              WHERE start_time > TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @days DAY))
            WHERE rn = 1 ORDER BY start_time""", days=days)
        tasks = self.safe(f"""
            SELECT * EXCEPT(rn) FROM (
              SELECT dag_id, run_id, task_id, state, try_number, start_time, end_time, duration_seconds,
                     ROW_NUMBER() OVER (PARTITION BY dag_id, run_id, task_id ORDER BY recorded_at DESC) AS rn
              FROM {self.t('ops', 'task_runs')}
              WHERE start_time > TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @days DAY))
            WHERE rn = 1 ORDER BY start_time""", days=days)
        latest = self._latest()
        daily = self.safe(f"""
            WITH dq AS (SELECT m5_date AS d, COUNTIF(status = 'PASS') AS dq_pass, COUNT(*) AS dq_total
                        FROM {self.t('ops', 'dq_results')}
                        WHERE m5_date > DATE_SUB(@d, INTERVAL @days DAY) GROUP BY 1),
                 fc AS (SELECT as_of_date AS d, ANY_VALUE(model_version) AS model_version
                        FROM {self.t('gold', 'demand_forecast')}
                        WHERE as_of_date > DATE_SUB(@d, INTERVAL @days DAY) AND horizon_day = 1 GROUP BY 1),
                 dr AS (SELECT as_of_date AS d,
                               CASE WHEN COUNTIF(status = 'ALERT') > 0 THEN 'ALERT'
                                    WHEN COUNTIF(status = 'WARN') > 0 THEN 'WARN' ELSE 'OK' END AS drift
                        FROM {self.t('ops', 'drift_metrics')}
                        WHERE as_of_date > DATE_SUB(@d, INTERVAL @days DAY) GROUP BY 1),
                 st AS (SELECT m5_date AS d, COUNTIF(status = 'MATCH') AS stream_match,
                               COUNTIF(status = 'MISMATCH') AS stream_mismatch
                        FROM {self.t('ops', 'stream_reconciliation')}
                        WHERE m5_date > DATE_SUB(@d, INTERVAL @days DAY) GROUP BY 1)
            SELECT d AS m5_date, dq_pass, dq_total, model_version, drift, stream_match, stream_mismatch
            FROM dq FULL JOIN fc USING (d) FULL JOIN dr USING (d) FULL JOIN st USING (d)
            ORDER BY d DESC""", d=latest, days=days)
        return {"runs": runs, "tasks": tasks, "daily": daily}

    # ------------------------------------------------------------------ data engineering
    def _tables(self, layer: str) -> list[dict]:
        ds = f"`{self.project}.{self.env}_{layer}"
        meta = {r["table_id"]: r for r in self.safe(f"""
            SELECT table_id, row_count, size_bytes, TIMESTAMP_MILLIS(last_modified_time) AS last_modified,
                   CASE type WHEN 2 THEN 'view' WHEN 3 THEN 'external' ELSE 'table' END AS kind
            FROM {ds}.__TABLES__`""")}
        cols = {r["table_name"]: r for r in self.safe(f"""
            SELECT table_name,
                   STRING_AGG(IF(is_partitioning_column = 'YES', column_name, NULL)) AS partitioned_by,
                   STRING_AGG(IF(clustering_ordinal_position IS NOT NULL, column_name, NULL), ', '
                              ORDER BY clustering_ordinal_position) AS clustered_by,
                   COUNT(*) AS columns
            FROM {ds}.INFORMATION_SCHEMA.COLUMNS` GROUP BY 1""")}
        parts = {r["table_name"]: r for r in self.safe(f"""
            SELECT table_name, COUNT(*) AS partitions, MAX(partition_id) AS latest_partition
            FROM {ds}.INFORMATION_SCHEMA.PARTITIONS`
            WHERE partition_id NOT IN ('__NULL__', '__UNPARTITIONED__') GROUP BY 1""")}
        out = []
        for name, m in sorted(meta.items()):
            c, pt = cols.get(name, {}), parts.get(name, {})
            out.append({"dataset": f"{self.env}_{layer}", "table": name, "kind": m["kind"], "rows": m["row_count"],
                        "mb": round((m["size_bytes"] or 0) / 1e6, 2), "last_modified": m["last_modified"],
                        "columns": c.get("columns"), "partitioned_by": c.get("partitioned_by"),
                        "clustered_by": c.get("clustered_by"), "partitions": pt.get("partitions"),
                        "latest_partition": pt.get("latest_partition")})
        return out

    @cached
    def engineering(self, days: int = 30) -> dict:
        latest = self._latest()
        dq = self.safe(f"""
            SELECT m5_date, check_name, table_name, status, failed_rows, details, checked_at
            FROM {self.t('ops', 'dq_results')}
            WHERE m5_date > DATE_SUB(@d, INTERVAL @days DAY) AND NOT STARTS_WITH(check_name, 'history_')
            ORDER BY m5_date DESC, table_name, check_name""", d=latest, days=days)
        facts = self.safe(f"""
            SELECT sale_date, COUNT(*) AS fact_rows, SUM(units) AS units
            FROM {self.t('gold', 'fct_daily_sales')}
            WHERE sale_date > DATE_SUB(@d, INTERVAL @days DAY) AND sale_date <= @d
            GROUP BY 1 ORDER BY 1""", d=latest, days=days)
        spark = self.safe(f"""
            SELECT DATE(start_time) AS day, dag_id, run_id, SUM(duration_seconds) AS seconds, COUNT(*) AS batches
            FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY dag_id, run_id, task_id ORDER BY recorded_at DESC) AS rn
                  FROM {self.t('ops', 'task_runs')}
                  WHERE start_time > TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @days DAY))
            WHERE rn = 1 AND STARTS_WITH(task_id, 'spark_')
            GROUP BY 1, 2, 3 ORDER BY 1""", days=days)
        minutes = self.safe(f"""
            SELECT minute, events, unique_events, stores FROM {self.t('gold', 'stream_minutely')}
            WHERE minute >= TIMESTAMP_SUB((SELECT MAX(minute) FROM {self.t('gold', 'stream_minutely')}), INTERVAL 90 MINUTE)
            ORDER BY minute""")
        recon = self.safe(f"""
            SELECT m5_date, store_id, batch_units, stream_units, stream_events, duplicates_dropped, diff_units, status
            FROM {self.t('ops', 'stream_reconciliation')}
            WHERE m5_date = (SELECT MAX(m5_date) FROM {self.t('ops', 'stream_reconciliation')}
                             WHERE m5_date > DATE_SUB(@d, INTERVAL 60 DAY) AND status != 'NO_STREAM')
            ORDER BY store_id""", d=latest)
        evals = self.safe(f"""
            SELECT eval_run_id, ANY_VALUE(model) AS model, MAX(run_at) AS run_at, COUNT(*) AS cases,
                   COUNTIF(passed) AS passed, COUNTIF(trajectory_ok) AS right_tools,
                   AVG(judge_score) AS judge, APPROX_QUANTILES(latency_seconds, 100)[OFFSET(50)] AS p50_seconds,
                   APPROX_QUANTILES(latency_seconds, 100)[OFFSET(95)] AS p95_seconds
            FROM {self.t('ops', 'agent_eval_results')}
            WHERE run_at > TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 400 DAY)
            GROUP BY 1 ORDER BY run_at DESC LIMIT 1""")
        for r in spark:
            r["est_cost_usd"] = spark_cost(r["seconds"] or 0)
        return {"as_of": latest.isoformat() if latest else None, "days": days, "dq": dq, "facts": facts,
                "spark": spark, "tables": self._tables("silver") + self._tables("gold") + self._tables("ops"),
                "stream": {"minutes": minutes, "reconciliation": recon,
                           "dead_letters": dead_letter_backlog(self.project)},
                "evals": evals[0] if evals else None,
                "pricing": {"dcu": SPARK_DCU, "usd_per_dcu_hour": DCU_HOUR_USD}}


# Dataproc Serverless: a batch uses at least 12 DCUs, standard tier $0.06 per
# DCU-hour. Task time includes batch start-up, so this is an estimate.
SPARK_DCU, DCU_HOUR_USD = 12, 0.06


def spark_cost(seconds: float) -> float:
    return round(seconds / 3600 * SPARK_DCU * DCU_HOUR_USD, 2)


def dead_letter_backlog(project: str, subscription: str = "sale-events-dlq-inspect") -> int | None:
    """Messages waiting in the dead-letter subscription (Cloud Monitoring),
    or None if the metric can't be read."""
    try:
        from datetime import timedelta, timezone

        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/monitoring.read"])
        now = datetime.now(timezone.utc)
        r = AuthorizedSession(creds).get(
            f"https://monitoring.googleapis.com/v3/projects/{project}/timeSeries",
            params={"filter": ('metric.type="pubsub.googleapis.com/subscription/num_undelivered_messages" '
                               f'AND resource.labels.subscription_id="{subscription}"'),
                    "interval.startTime": (now - timedelta(hours=6)).isoformat(),
                    "interval.endTime": now.isoformat()}, timeout=10)
        r.raise_for_status()
        series = r.json().get("timeSeries", [])
        if not series:
            return 0  # no series = nothing has ever waited there
        return int(series[0]["points"][0]["value"].get("int64Value", 0))
    except Exception:  # noqa: BLE001 - optional detail
        return None


def make_data():
    kind = os.environ.get("DASHBOARD_DATA", "bigquery").lower()
    if kind == "fake":
        from fake import FakeData

        return FakeData()
    return BigQueryData()


def dumps(obj) -> str:
    return json.dumps(jsonable(obj))
