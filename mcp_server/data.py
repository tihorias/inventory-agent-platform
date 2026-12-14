"""Read-only data access for the MCP tools.

Every query is parameterised and reads only the gold and ops datasets. The
server's service account (`mcp-server`) has viewer rights on those two
datasets and nothing else, so even a buggy or manipulated tool call cannot
change data or read the raw bronze layer.
"""

from __future__ import annotations

import math
from datetime import date, datetime

import pandas as pd


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe list of dicts (dates as ISO strings, NaN as None)."""
    out = []
    for row in df.to_dict("records"):
        clean = {}
        for k, v in row.items():
            if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA or v is pd.NaT:
                clean[k] = None
            elif isinstance(v, (pd.Timestamp, datetime, date)):
                clean[k] = v.isoformat()
            elif hasattr(v, "item"):  # numpy scalars
                clean[k] = v.item()
            else:
                clean[k] = v
        out.append(clean)
    return out


class InventoryData:
    """All the SQL the tools need, in one place."""

    def __init__(self, warehouse):
        self.wh = warehouse

    def t(self, layer: str, name: str) -> str:
        return self.wh.table(layer, name)

    # --- dates -----------------------------------------------------------------
    def latest_dates(self) -> dict:
        df = self.wh.query(f"""
            SELECT
              (SELECT MAX(sale_date) FROM {self.t('gold', 'fct_daily_sales')}) AS latest_sales_date,
              (SELECT MAX(as_of_date) FROM {self.t('gold', 'reorder_recommendations')}) AS latest_decision_date,
              (SELECT MAX(_loaded_at) FROM {self.t('gold', 'fct_daily_sales')}) AS last_loaded_at
        """)
        return records(df)[0]

    def latest_decision_date(self) -> date | None:
        value = self.latest_dates().get("latest_decision_date")
        return date.fromisoformat(value) if value else None

    # --- items -----------------------------------------------------------------
    def search_items(self, text: str, store_id: str | None, limit: int) -> list[dict]:
        df = self.wh.query(f"""
            SELECT i.item_id, i.dept_id, i.current_avg_price,
                   ROUND(AVG(f.units), 2) AS avg_daily_units_28d
            FROM {self.t('gold', 'dim_item')} i
            JOIN {self.t('gold', 'fct_daily_sales')} f USING (item_id)
            WHERE STRPOS(LOWER(i.item_id), LOWER(@text)) > 0
              AND (@store = '' OR f.store_id = @store)
              AND f.sale_date >= DATE_SUB((SELECT MAX(sale_date) FROM {self.t('gold', 'fct_daily_sales')}), INTERVAL 27 DAY)
            GROUP BY 1, 2, 3
            ORDER BY avg_daily_units_28d DESC
            LIMIT @limit
        """, text=text, store=store_id or "", limit=limit)
        return records(df)

    def stores(self) -> list[dict]:
        return records(self.wh.query(f"SELECT * FROM {self.t('gold', 'dim_store')} ORDER BY store_id"))

    # --- one series ------------------------------------------------------------
    def sales_history(self, store_id: str, item_id: str, days: int) -> list[dict]:
        df = self.wh.query(f"""
            SELECT f.sale_date, f.units, f.sell_price, f.revenue, f.is_event_day, f.is_snap_day,
                   d.event_name, f.temp_max_c
            FROM {self.t('gold', 'fct_daily_sales')} f
            LEFT JOIN {self.t('gold', 'dim_date')} d ON d.date_key = f.sale_date
            WHERE f.store_id = @store AND f.item_id = @item
              AND f.sale_date > DATE_SUB((SELECT MAX(sale_date) FROM {self.t('gold', 'fct_daily_sales')}), INTERVAL @days DAY)
            ORDER BY f.sale_date
        """, store=store_id, item=item_id, days=days)
        return records(df)

    def inventory(self, store_id: str, item_id: str, day: date) -> tuple[list[dict], list[dict]]:
        position = self.wh.query(f"""
            SELECT * EXCEPT(_created_at) FROM {self.t('gold', 'inventory_position')}
            WHERE as_of_date = @d AND store_id = @store AND item_id = @item
        """, d=day, store=store_id, item=item_id)
        # actual_arrival_date is the simulator's secret: a planner only knows
        # the EXPECTED date, so the tool doesn't reveal the real one.
        orders = self.wh.query(f"""
            SELECT order_id, supplier, quantity, order_date, expected_arrival_date
            FROM {self.t('gold', 'open_orders')}
            WHERE as_of_date = @d AND store_id = @store AND item_id = @item
            ORDER BY expected_arrival_date
        """, d=day, store=store_id, item=item_id)
        return records(position), records(orders)

    def forecast(self, store_id: str, item_id: str, day: date) -> tuple[list[dict], list[dict]]:
        fc = self.wh.query(f"""
            SELECT forecast_date, horizon_day, forecast_units, method
            FROM {self.t('gold', 'demand_forecast')}
            WHERE as_of_date = @d AND store_id = @store AND item_id = @item
            ORDER BY horizon_day
        """, d=day, store=store_id, item=item_id)
        sel = self.wh.query(f"""
            SELECT method, wape_lightgbm, wape_weekday_profile, wape_moving_average, history_days
            FROM {self.t('ops', 'forecast_selection')}
            WHERE as_of_date = @d AND store_id = @store AND item_id = @item
        """, d=day, store=store_id, item=item_id)
        return records(fc), records(sel)

    def stored_recommendation(self, store_id: str, item_id: str, day: date) -> list[dict]:
        return records(self.wh.query(f"""
            SELECT * EXCEPT(_created_at) FROM {self.t('gold', 'reorder_recommendations')}
            WHERE as_of_date = @d AND store_id = @store AND item_id = @item
        """, d=day, store=store_id, item=item_id))

    # --- portfolio views -------------------------------------------------------
    def alerts(self, day: date, store_id: str | None, limit: int) -> list[dict]:
        df = self.wh.query(f"""
            WITH arrivals AS (
              -- Expected (not actual) dates only: a planner can't see the future either.
              SELECT store_id, item_id, MIN(expected_arrival_date) AS next_expected_arrival,
                     SUM(quantity) AS units_on_order
              FROM {self.t('gold', 'open_orders')} WHERE as_of_date = @d GROUP BY 1, 2)
            SELECT p.store_id, p.item_id, p.on_hand_end, p.on_order_units, p.overdue_units, p.days_of_cover,
                   p.lost_sales_units, p.is_stockout, r.action, r.order_units, r.supplier,
                   r.network_action, r.guard_changed, r.overstock_rule, r.guard_reasons,
                   a.next_expected_arrival
            FROM {self.t('gold', 'inventory_position')} p
            JOIN {self.t('gold', 'reorder_recommendations')} r USING (as_of_date, store_id, item_id)
            LEFT JOIN arrivals a USING (store_id, item_id)
            WHERE p.as_of_date = @d AND (@store = '' OR p.store_id = @store)
            ORDER BY p.is_stockout DESC, p.days_of_cover ASC NULLS LAST, r.order_units DESC
            LIMIT @limit
        """, d=day, store=store_id or "", limit=limit)
        return records(df)

    def decision_summary(self, day: date, store_id: str | None) -> list[dict]:
        return records(self.wh.query(f"""
            SELECT store_id, action, COUNT(*) AS items, SUM(order_units) AS units,
                   COUNTIF(guard_changed) AS guard_overrides
            FROM {self.t('gold', 'reorder_recommendations')}
            WHERE as_of_date = @d AND (@store = '' OR store_id = @store)
            GROUP BY store_id, action ORDER BY store_id, units DESC
        """, d=day, store=store_id or ""))

    def store_kpis(self, store_id: str | None, days: int) -> list[dict]:
        return records(self.wh.query(f"""
            WITH s AS (
              SELECT sale_date, store_id, total_units, total_revenue, is_event_day, temp_max_c
              FROM {self.t('gold', 'agg_daily_store_sales')}
              WHERE sale_date > DATE_SUB((SELECT MAX(sale_date) FROM {self.t('gold', 'agg_daily_store_sales')}), INTERVAL @days DAY)
                AND (@store = '' OR store_id = @store)
            ), i AS (
              SELECT as_of_date AS sale_date, store_id,
                     SAFE_DIVIDE(SUM(sold_units), SUM(demand_units)) AS fill_rate,
                     SUM(lost_sales_units) AS lost_sales_units,
                     COUNTIF(is_stockout) AS stockout_items
              FROM {self.t('gold', 'inventory_position')}
              GROUP BY 1, 2
            )
            SELECT s.*, ROUND(i.fill_rate, 4) AS fill_rate, i.lost_sales_units, i.stockout_items
            FROM s LEFT JOIN i USING (sale_date, store_id)
            ORDER BY store_id, sale_date
        """, store=store_id or "", days=days))

    def data_quality(self, day: date) -> list[dict]:
        return records(self.wh.query(f"""
            SELECT check_name, table_name, status, failed_rows, details
            FROM {self.t('ops', 'dq_results')} WHERE m5_date = @d ORDER BY status, check_name
        """, d=day))

    # --- Day 3: models and the live stream ---------------------------------------
    def _safe(self, sql: str, **params) -> list[dict] | None:
        """Tables created on Day 3 may not have data yet: None instead of an error."""
        try:
            return records(self.wh.query(sql, **params))
        except Exception:
            return None

    def model_evaluations(self, limit: int = 4) -> list[dict] | None:
        return self._safe(f"""
            SELECT evaluated_at, version, role, holdout_cutoff, wape, bias, wape_week1, promoted, decision_reason
            FROM {self.t('ops', 'model_evaluations')} ORDER BY evaluated_at DESC, role DESC LIMIT @n
        """, n=limit)

    def drift(self) -> list[dict] | None:
        return self._safe(f"""
            SELECT as_of_date, metric, value, status, details, model_version
            FROM {self.t('ops', 'drift_metrics')}
            WHERE as_of_date = (SELECT MAX(as_of_date) FROM {self.t('ops', 'drift_metrics')})
        """)

    def accuracy_trend(self, days: int = 14) -> list[dict] | None:
        return self._safe(f"""
            SELECT as_of_date, ROUND(SUM(abs_error) / NULLIF(SUM(actual_units), 0), 4) AS wape_1_7d,
                   ANY_VALUE(model_version) AS model_version
            FROM {self.t('ops', 'forecast_accuracy')} WHERE horizon_day <= 7
            GROUP BY 1 ORDER BY 1 DESC LIMIT @n
        """, n=days)

    def live_sales(self, store_id: str | None, item_id: str | None, limit: int) -> dict:
        day = self._safe(f"SELECT MAX(sale_date) AS d FROM {self.t('gold', 'live_sales')}")
        if not day or not day[0]["d"]:
            return {"sale_date": None, "stores": [], "items": []}
        d = date.fromisoformat(day[0]["d"])
        stores = self._safe(f"""
            SELECT store_id, SUM(units) AS units, SUM(transactions) AS transactions, ROUND(SUM(revenue), 2) AS revenue,
                   MAX(last_sale_local) AS last_sale_local, MAX(last_received_at) AS last_received_at
            FROM {self.t('gold', 'live_sales')} WHERE sale_date = @d AND (@store = '' OR store_id = @store)
            GROUP BY 1 ORDER BY 1
        """, d=d, store=store_id or "")
        items = self._safe(f"""
            SELECT store_id, item_id, units, transactions, revenue, last_sale_local
            FROM {self.t('gold', 'live_sales')}
            WHERE sale_date = @d AND (@store = '' OR store_id = @store) AND (@item = '' OR item_id = @item)
            ORDER BY units DESC LIMIT @n
        """, d=d, store=store_id or "", item=item_id or "", n=limit)
        return {"sale_date": d.isoformat(), "stores": stores or [], "items": items or []}

    def pipeline_runs(self, days: int, dag_id: str | None) -> list[dict] | None:
        """Latest row per Airflow run (a re-run appends a newer row) in the last
        `days` days, with the ids of tasks that failed."""
        return self._safe(f"""
            WITH runs AS (
              SELECT * EXCEPT(rn) FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY dag_id, run_id ORDER BY recorded_at DESC) AS rn
                FROM {self.t('ops', 'pipeline_runs')}
                WHERE start_time >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @days DAY)
                  AND (@dag = '' OR dag_id = @dag))
              WHERE rn = 1),
            failed AS (
              SELECT dag_id, run_id, STRING_AGG(DISTINCT task_id, ', ') AS failed_tasks
              FROM {self.t('ops', 'task_runs')}
              WHERE start_time >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @days DAY)
                AND state IN ('failed', 'upstream_failed')
              GROUP BY 1, 2)
            SELECT r.dag_id, r.run_id, r.run_type, r.state, r.m5_date, r.start_time, r.end_time,
                   r.duration_seconds, f.failed_tasks
            FROM runs r LEFT JOIN failed f USING (dag_id, run_id)
            ORDER BY r.start_time DESC LIMIT 200
        """, days=days, dag=dag_id or "")

    def latest_briefing(self) -> list[dict]:
        return records(self.wh.query(f"""
            SELECT as_of_date, generated_at, briefing, tools_used
            FROM {self.t('ops', 'agent_briefings')}
            WHERE status = 'ok' ORDER BY generated_at DESC LIMIT 1
        """))
