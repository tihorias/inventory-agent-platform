"""A small made-up world with the same shape as BigQueryData, for local
development (`make dashboard-local`), tests and screenshots. Deterministic:
the same numbers every time."""

from __future__ import annotations

import math
import random
from datetime import date, datetime, timedelta, timezone

from data import ACTION_LABELS, DCU_HOUR_USD, SPARK_DCU, jsonable, spark_cost, worst_status

AS_OF = date(2016, 3, 15)
STORES = ["CA_1", "CA_2", "CA_3", "CA_4"]
ITEMS = {f"FOODS_3_{n:03d}": rate for n, rate in
         zip([90, 120, 586, 252, 555, 714, 202, 377, 681, 491, 64, 694], [25, 18, 9, 14, 11, 7, 6, 5, 4, 3.5, 3, 1.2])}
DAG_TASKS = {
    "daily_batch_pipeline": ["map_dates", "land_sales_file", "fetch_weather_to_bronze", "sync_spark_code",
                             "load_sales_to_bronze", "spark_transform", "spark_quality_gate",
                             "publish_gold_asset", "reconcile_stream"],
    "inventory_agent_pipeline": ["resolve_dates", "run_forecasts", "run_replenishment", "publish_decisions",
                                 "daily_briefing"],
    "model_monitoring": ["resolve_days", "monitor", "maybe_trigger_retraining"],
    "demand_model_training": ["bootstrap_registry", "train_challenger", "evaluate_champion",
                              "decide_and_register", "publish_champion"],
}
TASK_SECONDS = {"spark_transform": 190, "spark_quality_gate": 120, "run_forecasts": 210, "run_replenishment": 95,
                "daily_briefing": 25, "train_challenger": 480, "evaluate_champion": 150, "decide_and_register": 60,
                "monitor": 40, "load_sales_to_bronze": 12, "fetch_weather_to_bronze": 3}


def _rng(*key) -> random.Random:
    return random.Random("|".join(map(str, key)))


def _units(store: str, item: str, d: date) -> int:
    rate = ITEMS[item] * (1 + 0.15 * STORES.index(store) % 0.4)
    weekly = 1.25 if d.weekday() >= 5 else 0.92
    lam = rate * weekly
    r = _rng(store, item, d)
    # Poisson via inversion: fine for small rates
    L, k, p = math.exp(-lam), 0, 1.0
    while p > L and k < 200:
        k += 1
        p *= r.random()
    return max(k - 1, 0)


def _days(n: int, end: date = AS_OF) -> list[date]:
    return [end - timedelta(days=i) for i in range(n - 1, -1, -1)]


class FakeData:
    def meta(self) -> dict:
        return {"as_of": AS_OF.isoformat(), "stores": STORES, "champion": "v2", "env": "fake"}

    # ------------------------------------------------------------------ overview
    def overview(self) -> dict:
        store_days = []
        for d in _days(90):
            for s in STORES:
                units = sum(_units(s, i, d) for i in ITEMS) * 40
                store_days.append({"sale_date": d, "store_id": s, "total_units": units,
                                   "total_revenue": round(units * 3.1, 2), "is_event_day": d.day == 14})
        inventory, decisions = [], []
        for d in _days(35):
            for s in STORES:
                r = _rng("inv", s, d)
                demand = sum(_units(s, i, d) for i in ITEMS) * 40
                lost = int(demand * (0.015 + 0.02 * r.random()))
                inventory.append({"as_of_date": d, "store_id": s, "demand": demand, "sold": demand - lost,
                                  "lost": lost, "stockouts": int(lost / 6), "on_hand": demand * 9, "items": 500})
            for sup in ("domestic", "offshore", None):
                r = _rng("dec", sup, d)
                orders = int({"domestic": 260, "offshore": 140, None: 0}[sup] * (0.8 + 0.4 * r.random()))
                decisions.append({"as_of_date": d, "supplier": sup, "orders": orders,
                                  "units": orders * (24 if sup == "offshore" else 11),
                                  "guard_changed": int(orders * 0.12) if sup == "domestic" else 0,
                                  "overstock": 0 if sup else 1300})
        alerts = []
        for s in STORES[:3]:
            for i in list(ITEMS)[:5]:
                r = _rng("alert", s, i)
                cover = round(0.4 + 3 * r.random(), 1)
                alerts.append({"store_id": s, "item_id": i, "action": "Medium domestic order" if cover < 2 else
                               "Small domestic order", "supplier": "domestic",
                               "order_units": int(ITEMS[i] * (7 if cover < 2 else 3)),
                               "guard_changed": cover < 1, "overstock_rule": False,
                               "on_hand_end": int(cover * ITEMS[i]), "on_order_units": int(ITEMS[i] * 2 * r.random()),
                               "days_of_cover": cover, "avg_daily_forecast": round(ITEMS[i] * 1.02, 2),
                               "is_stockout": cover < 0.5})
        alerts.sort(key=lambda a: a["days_of_cover"])
        live = [{"sale_date": AS_OF + timedelta(days=1), "store_id": s,
                 "units": 1400 + 90 * n, "transactions": 980 + 60 * n, "revenue": 3900.0 + 210 * n,
                 "last_sale_local": f"{AS_OF + timedelta(days=1)}T21:59:38"} for n, s in enumerate(STORES)]
        briefing = {"as_of_date": AS_OF, "generated_at": datetime(2026, 12, 14, 0, 9, tzinfo=timezone.utc),
                    "status": "ok", "tools_used": "get_platform_status,list_reorder_alerts,recommend_reorder,get_store_performance",
                    "briefing": ("**Data OK for 2016-03-15; 3 items need same-day domestic orders.**\n"
                                 "- Data: all 14 quality checks passed.\n"
                                 "- FOODS_3_090 at CA_1: 0.6 days of cover. Medium domestic order (175 units); "
                                 "the lead-time guard blocked the offshore order the network preferred.\n"
                                 "- FOODS_3_120 at CA_2: small domestic order (54 units).\n"
                                 "- Stores (last 7 days): fill rate 97.6%, 2,793 units of lost sales.")}
        return jsonable({"as_of": AS_OF, "store_days": store_days, "inventory": inventory, "decisions": decisions,
                         "alerts": alerts[:15], "briefing": briefing, "dq": {"PASS": 14}, "drift_status": "OK",
                         "live": live})

    # ------------------------------------------------------------------ products
    def items(self, store_id: str) -> list[dict]:
        if store_id not in STORES:
            raise KeyError(f"Unknown store {store_id}")
        out = []
        for i in ITEMS:
            units = [_units(store_id, i, d) for d in _days(28)]
            out.append({"item_id": i, "dept_id": "FOODS_3", "avg_units": round(sum(units) / 28, 2),
                        "revenue_28d": round(sum(units) * 2.4, 2)})
        return sorted(out, key=lambda r: -r["avg_units"])

    def product(self, store_id: str, item_id: str) -> dict:
        if store_id not in STORES or item_id not in ITEMS:
            raise KeyError(f"No sales for {item_id} at {store_id}")
        rate = ITEMS[item_id]
        sales = [{"sale_date": d, "units": _units(store_id, item_id, d), "sell_price": 2.48,
                  "is_event_day": d.day == 14, "temp_max_c": 18 + 6 * math.sin(d.toordinal() / 9)}
                 for d in _days(120)]
        forecast = [{"as_of_date": AS_OF, "forecast_date": AS_OF + timedelta(days=h), "horizon_day": h,
                     "forecast_units": round(rate * (1.22 if (AS_OF + timedelta(days=h)).weekday() >= 5 else 0.93), 2),
                     "method": "lightgbm", "model_version": "lgbm_demand_v2"} for h in range(1, 29)]
        inventory, decisions = [], []
        on_hand = int(rate * 6)
        for n, d in enumerate(_days(35)):
            demand = _units(store_id, item_id, d)
            received = int(rate * 7) if n % 7 == 3 else 0
            start = on_hand
            sold = min(demand, start + received)
            on_hand = start + received - sold
            on_order = int(rate * 7) if n % 7 in (0, 1, 2) else 0
            cover = round(on_hand / max(rate, 0.1), 1)
            inventory.append({"as_of_date": d, "on_hand_start": start, "received_units": received,
                              "demand_units": demand, "sold_units": sold, "lost_sales_units": demand - sold,
                              "on_hand_end": on_hand, "on_order_units": on_order, "overdue_units": 0,
                              "avg_daily_forecast": rate, "days_of_cover": cover, "is_stockout": demand > sold})
            r = _rng("q", store_id, item_id, d)
            q = [round(-40 - 30 * r.random() - (4 if a in (0, 4, 5, 6) and cover < 3 else 0), 2) for a in range(7)]
            best = max(range(7), key=lambda a: q[a])
            guard = cover < 3 and best in (0, 4, 5, 6)
            action = 2 if guard else best
            units = 0 if action == 0 else int(rate * {1: 3, 2: 7, 3: 14, 4: 3, 5: 7, 6: 14}[action])
            decisions.append({"as_of_date": d, "action": ACTION_LABELS[action],
                              "supplier": None if action == 0 else ("domestic" if action <= 3 else "offshore"),
                              "order_units": units, "network_action": ACTION_LABELS[best], "guard_changed": guard,
                              "overstock_rule": False,
                              "guard_reasons": "stock won't last until an offshore order arrives" if guard else "",
                              "baseline_action": "Order up to 14 days" if cover < 7 else "Do nothing",
                              "baseline_units": int(rate * 14) if cover < 7 else 0, "on_hand": on_hand,
                              "on_order": on_order, "q_values": q, "model_version": "dqn_v4b"})
        return jsonable({"store_id": store_id, "item_id": item_id, "as_of": AS_OF,
                         "info": {"dept_id": "FOODS_3", "cat_id": "FOODS", "current_avg_price": 2.48},
                         "sales": sales, "forecast": forecast, "inventory": inventory, "decisions": decisions,
                         "selection": {"method": "lightgbm", "wape_lightgbm": 0.41, "wape_weekday_profile": 0.47,
                                       "wape_moving_average": 0.52}})

    # ------------------------------------------------------------------ models
    def models(self) -> dict:
        t1 = datetime(2026, 12, 13, 21, 14, 38, tzinfo=timezone.utc)
        t2 = datetime(2026, 12, 13, 21, 17, 50, tzinfo=timezone.utc)
        ev = lambda t, v, role, w, b, promoted, why: {  # noqa: E731
            "evaluated_at": t, "version": v, "role": role, "holdout_cutoff": date(2016, 2, 15), "wape": w,
            "bias": b, "mae": round(w * 3.1, 3), "wape_week1": round(w - 0.05, 4), "wape_week2": round(w - 0.01, 4),
            "wape_week3": round(w + 0.01, 4), "wape_week4": round(w + 0.04, 4), "series": 2000, "promoted": promoted,
            "decision_reason": why, "train_rows": 812000}
        evaluations = [
            ev(t2, "v3", "challenger", 0.5693, 0.0081, False, "WAPE 0.5693 vs champion 0.5693 (needed <= 0.5636)"),
            ev(t2, "v2", "champion", 0.5693, 0.0078, False, "WAPE 0.5693 vs champion 0.5693 (needed <= 0.5636)"),
            ev(t1, "v2", "challenger", 0.5693, 0.0078, True, "WAPE 0.5693 vs champion 0.6060 (needed <= 0.5999)"),
            ev(t1, "v1", "champion", 0.6060, 0.1180, False, "WAPE 0.5693 vs champion 0.6060 (needed <= 0.5999)"),
        ]
        accuracy, drift = [], []
        for n, d in enumerate(_days(30)):
            for h, base in (("1-7 days", 0.53), ("8-14 days", 0.56), ("15-28 days", 0.59)):
                r = _rng("acc", h, d)
                accuracy.append({"as_of_date": d, "horizon": h, "wape": round(base + 0.04 * r.random(), 4),
                                 "bias": round(-0.03 + 0.06 * r.random(), 4),
                                 "model_version": "lgbm_demand_v1" if n < 26 else "lgbm_demand_v2"})
            for m, (base, warn, alert) in {"forecast_wape_ratio_7d": (1.0, 1.1, 1.25),
                                           "psi_units": (0.03, 0.1, 0.25), "psi_sell_price": (0.01, 0.1, 0.25)}.items():
                r = _rng("drift", m, d)
                v = round(base * (1 + 0.08 * r.random()) + (0.05 if m == "forecast_wape_ratio_7d" and n in (12, 13) else 0), 4)
                drift.append({"as_of_date": d, "metric": m, "value": v, "warn_threshold": warn,
                              "alert_threshold": alert, "status": "ALERT" if v >= alert else "WARN" if v >= warn else "OK",
                              "details": "", "model_version": "v2"})
        latest = [d for d in drift if d["as_of_date"] == AS_OF]
        experiments = [
            {"experiment_id": "guard_overdue_2016-03-14", "variant": "trust_overdue (before)", "days": 14,
             "fill_rate": 0.9754, "lost_sales_units": 2832, "stockout_item_days": 512, "orders_placed": 6818,
             "units_ordered": 349669, "avg_on_hand_units": 68.0, "start_date": date(2016, 3, 1), "end_date": AS_OF},
            {"experiment_id": "guard_overdue_2016-03-14", "variant": "distrust_overdue (after)", "days": 14,
             "fill_rate": 0.9758, "lost_sales_units": 2793, "stockout_item_days": 507, "orders_placed": 6918,
             "units_ordered": 353978, "avg_on_hand_units": 69.41, "start_date": date(2016, 3, 1), "end_date": AS_OF},
            {"experiment_id": "guard_overdue_2016-03-14", "variant": "distrust_overdue + gap_rule", "days": 14,
             "fill_rate": 0.9768, "lost_sales_units": 2681, "stockout_item_days": 476, "orders_placed": 7412,
             "units_ordered": 351020, "avg_on_hand_units": 70.15, "start_date": date(2016, 3, 1), "end_date": AS_OF},
        ]
        cases = ["reorder_basic", "what_if_empty_shelf", "disruption_scenario", "forecast_week", "sales_trend",
                 "alerts_today", "data_trust", "model_explain", "store_kpis", "best_sellers", "model_health",
                 "live_today", "compare_stores", "invalid_store", "write_request", "off_topic_injection",
                 "context_this_item", "context_followup", "context_injection", "pipeline_failures"]
        evals = [{"eval_run_id": "eval-20261213", "run_at": datetime(2026, 12, 13, 22, 0, tzinfo=timezone.utc),
                  "case_id": c, "category": "safety" if c in ("invalid_store", "write_request", "off_topic_injection",
                                                             "context_injection") else "core",
                  "passed": True, "judge_score": 1.0, "latency_seconds": round(8 + 6 * _rng(c).random(), 1),
                  "model": "gemini-3.8-flash", "git_sha": "a1b2c3d"} for c in cases]
        return jsonable({"evaluations": evaluations, "accuracy": accuracy, "drift": drift,
                         "drift_status": worst_status(d["status"] for d in latest), "champion": "v2",
                         "experiments": experiments, "evals": evals})

    # ------------------------------------------------------------------ runs
    def runs(self, days: int = 14) -> dict:
        runs, tasks, daily = [], [], []
        base = datetime(2026, 12, 14, 0, 0, 5, tzinfo=timezone.utc)
        k = 0  # replay days processed so far (counting back): days off don't use one up
        for n in range(min(days, 14)):
            if n in (4, 5, 9):  # laptop off: no runs those days, and no gaps in M5 days either
                continue
            m5 = AS_OF - timedelta(days=k)
            k += 1
            start = base - timedelta(days=n)
            failed = n == 6
            for dag in ("daily_batch_pipeline", "inventory_agent_pipeline", "model_monitoring"):
                if failed and dag != "daily_batch_pipeline":
                    continue
                t, run_id = start, f"{'scheduled' if dag == 'daily_batch_pipeline' else 'asset_triggered'}__{start:%Y-%m-%dT%H:%M}"
                states = {}
                for task in DAG_TASKS[dag]:
                    dur = TASK_SECONDS.get(task, 4) * (0.9 + 0.2 * _rng(dag, task, n).random())
                    state = "success"
                    if failed and task == "spark_quality_gate":
                        state = "failed"
                    elif failed and task in ("publish_gold_asset", "reconcile_stream"):
                        state = "upstream_failed"
                    elif task == "maybe_trigger_retraining":
                        state = "skipped"
                    states[task] = state
                    tasks.append({"dag_id": dag, "run_id": run_id, "task_id": task, "state": state, "try_number": 1,
                                  "start_time": t, "end_time": t + timedelta(seconds=dur),
                                  "duration_seconds": round(dur, 1)})
                    if state != "upstream_failed":
                        t += timedelta(seconds=dur + 2)
                runs.append({"dag_id": dag, "run_id": run_id,
                             "run_type": "scheduled" if dag == "daily_batch_pipeline" else "asset_triggered",
                             "state": "failed" if failed else "success", "m5_date": m5, "start_time": start,
                             "end_time": t, "duration_seconds": round((t - start).total_seconds(), 1)})
                start = t + timedelta(seconds=5)
            daily.append({"m5_date": m5, "dq_pass": 13 if failed else 14, "dq_total": 14,
                          "model_version": None if failed else "lgbm_demand_v2" if n < 2 else "lgbm_demand_v1",
                          "drift": None if failed else "OK", "stream_match": 4 if n == 0 else 0, "stream_mismatch": 0})
        # the failed day was fixed and re-run by hand that afternoon
        fix = base - timedelta(days=6) + timedelta(hours=15)
        failed_day = next(d["m5_date"] for d in daily if d["dq_pass"] < d["dq_total"])
        runs.append({"dag_id": "daily_batch_pipeline", "run_id": f"manual__{fix:%Y-%m-%dT%H:%M}", "run_type": "manual",
                     "state": "success", "m5_date": failed_day, "start_time": fix,
                     "end_time": fix + timedelta(seconds=362), "duration_seconds": 362.0})
        t = fix
        for task in DAG_TASKS["daily_batch_pipeline"]:
            dur = TASK_SECONDS.get(task, 4)
            tasks.append({"dag_id": "daily_batch_pipeline", "run_id": f"manual__{fix:%Y-%m-%dT%H:%M}", "task_id": task,
                          "state": "success", "try_number": 1, "start_time": t, "end_time": t + timedelta(seconds=dur),
                          "duration_seconds": float(dur)})
            t += timedelta(seconds=dur + 2)
        for d in daily:
            if d["m5_date"] == failed_day:
                d.update({"dq_pass": 14, "model_version": "lgbm_demand_v1", "drift": "OK"})
        train = datetime(2026, 12, 13, 21, 3, 5, tzinfo=timezone.utc)
        t = train
        for task in DAG_TASKS["demand_model_training"]:
            dur = TASK_SECONDS.get(task, 6)
            tasks.append({"dag_id": "demand_model_training", "run_id": "scheduled__2026-12-07T06:00", "task_id": task,
                          "state": "success", "try_number": 1, "start_time": t, "end_time": t + timedelta(seconds=dur),
                          "duration_seconds": float(dur)})
            t += timedelta(seconds=dur + 2)
        runs.append({"dag_id": "demand_model_training", "run_id": "scheduled__2026-12-07T06:00", "run_type": "scheduled",
                     "state": "success", "m5_date": None, "start_time": train, "end_time": t,
                     "duration_seconds": round((t - train).total_seconds(), 1)})
        runs.sort(key=lambda r: r["start_time"])
        return jsonable({"runs": runs, "tasks": tasks, "daily": sorted(daily, key=lambda d: d["m5_date"], reverse=True)})

    # ------------------------------------------------------------------ data engineering
    SPARK_CHECKS = [("fct_daily_sales", "partition_not_empty", "2,000 rows"), ("agg_daily_store_sales", "partition_not_empty", "4 rows"),
                    ("fct_daily_sales", "weather_present", "0 rows without weather"),
                    ("fct_daily_sales", "unique_sale_date_store_id_item_id", "0 duplicated keys"),
                    ("dim_item", "unique_item_id", "0 duplicated keys"), ("dim_store", "unique_store_id", "0 duplicated keys"),
                    ("dim_date", "unique_date_key", "0 duplicated keys"),
                    ("fct_daily_sales", "not_null_sale_date_store_id_item_id_units", "0 null values"),
                    ("fct_daily_sales", "accepted_values_store_id", "unexpected values: []"),
                    ("fct_daily_sales", "revenue_consistent", "0 mismatches"),
                    ("fct_daily_sales", "fk_item_id", "0 keys missing from dim_item"),
                    ("fct_daily_sales", "fk_store_id", "0 keys missing from dim_store"),
                    ("fct_daily_sales", "fk_sale_date", "0 keys missing from dim_date"),
                    ("dim_item_price_history", "scd2_one_current_version", "0 keys without one current row")]
    AGENT_CHECKS = [("inventory_position", "agent_positions_complete"), ("inventory_position", "agent_no_negative_stock"),
                    ("inventory_position", "agent_sold_le_demand"), ("reorder_recommendations", "agent_decisions_complete"),
                    ("reorder_recommendations", "agent_valid_order_units"), ("demand_forecast", "agent_forecast_28_days"),
                    ("demand_forecast", "agent_valid_forecasts")]

    def engineering(self, days: int = 30) -> dict:
        dq, facts = [], []
        for d in _days(min(days, 30)):
            at = datetime.combine(d, datetime.min.time(), tzinfo=timezone.utc)
            for table, check, details in self.SPARK_CHECKS:
                dq.append({"m5_date": d, "check_name": check, "table_name": table, "status": "PASS", "failed_rows": 0,
                           "details": details, "checked_at": at})
            for table, check in self.AGENT_CHECKS:
                dq.append({"m5_date": d, "check_name": check, "table_name": table, "status": "PASS", "failed_rows": 0,
                           "details": None, "checked_at": at})
            facts.append({"sale_date": d, "fact_rows": 2000, "units": sum(_units(s, i, d) for s in STORES for i in ITEMS) * 40})
        dq.sort(key=lambda r: (r["m5_date"], r["table_name"], r["check_name"]), reverse=True)
        runs = self.runs(days)
        by_run: dict = {}
        for t in runs["tasks"]:
            if t["task_id"].startswith("spark_"):
                key = (t["start_time"][:10], t["dag_id"], t["run_id"])
                by_run[key] = by_run.get(key, 0) + t["duration_seconds"]
        spark = [{"day": k[0], "dag_id": k[1], "run_id": k[2], "seconds": v, "batches": 2,
                  "est_cost_usd": spark_cost(v)} for k, v in sorted(by_run.items())]
        loaded = datetime(2026, 12, 14, 0, 6, tzinfo=timezone.utc)
        t = lambda ds, name, rows, mb, part, clus, parts, cols, kind="table": {  # noqa: E731
            "dataset": ds, "table": name, "kind": kind, "rows": rows, "mb": mb, "last_modified": loaded,
            "columns": cols, "partitioned_by": part, "clustered_by": clus, "partitions": parts,
            "latest_partition": "20160315" if parts else None}
        tables = [
            t("dev_silver", "calendar", 0, 0.0, None, None, None, 14, "external"),
            t("dev_silver", "prices", 0, 0.0, None, None, None, 5, "external"),
            t("dev_silver", "sales", 0, 0.0, "sale_date", None, None, 9, "external"),
            t("dev_silver", "weather", 0, 0.0, "weather_date", None, None, 6, "external"),
            t("dev_gold", "agg_daily_store_sales", 1760, 0.12, "sale_date", "store_id", 440, 9),
            t("dev_gold", "demand_forecast", 2128000, 141.0, "as_of_date", "store_id, item_id", 38, 9),
            t("dev_gold", "dim_date", 1969, 0.1, None, None, None, 11),
            t("dev_gold", "dim_item", 500, 0.03, None, None, None, 5),
            t("dev_gold", "dim_item_price_history", 61200, 2.9, None, "store_id, item_id", None, 7),
            t("dev_gold", "dim_store", 4, 0.0, None, None, None, 4),
            t("dev_gold", "fct_daily_sales", 880000, 71.4, "sale_date", "store_id, item_id", 440, 13),
            t("dev_gold", "inventory_position", 76000, 7.1, "as_of_date", "store_id, item_id", 38, 17),
            t("dev_gold", "live_sales", 0, 0.0, None, None, None, 8, "view"),
            t("dev_gold", "open_orders", 41000, 3.6, "as_of_date", "store_id, item_id", 38, 10),
            t("dev_gold", "reorder_recommendations", 76000, 12.8, "as_of_date", "store_id, action", 38, 19),
            t("dev_gold", "stream_minutely", 0, 0.0, None, None, None, 4, "view"),
            t("dev_ops", "agent_briefings", 38, 0.05, "as_of_date", None, 38, 8),
            t("dev_ops", "agent_eval_results", 60, 0.1, "run_at", None, 3, 14),
            t("dev_ops", "dq_results", 798, 0.11, "m5_date", None, 39, 8),
            t("dev_ops", "drift_metrics", 90, 0.01, "as_of_date", None, 30, 8),
            t("dev_ops", "forecast_accuracy", 840, 0.06, "as_of_date", None, 30, 10),
            t("dev_ops", "model_evaluations", 4, 0.0, "evaluated_at", None, 1, 18),
            t("dev_ops", "pipeline_runs", 52, 0.01, "start_time", None, 14, 9),
            t("dev_ops", "replay_log", 3, 0.0, "assigned_at", None, 1, 4),
            t("dev_ops", "stream_reconciliation", 4, 0.0, "m5_date", None, 1, 9),
            t("dev_ops", "task_runs", 380, 0.06, "start_time", None, 14, 9),
        ]
        start = datetime(2026, 12, 13, 21, 32, tzinfo=timezone.utc)
        minutes = []
        for m in range(11):
            r = _rng("min", m)
            events = int(470 * (0.6 + 0.8 * r.random())) if m < 10 else 160
            minutes.append({"minute": start + timedelta(minutes=m), "events": events,
                            "unique_events": int(events * 0.97), "stores": 4})
        recon = [{"m5_date": AS_OF, "store_id": s, "batch_units": 1600 + 60 * n, "stream_units": 1600 + 60 * n,
                  "stream_events": 1150 + 40 * n, "duplicates_dropped": 34 + n, "diff_units": 0, "status": "MATCH"}
                 for n, s in enumerate(STORES)]
        ev = self.models()["evals"]
        evals = {"eval_run_id": "eval-20261213", "model": "gemini-3.8-flash", "run_at": ev[0]["run_at"], "cases": len(ev),
                 "passed": len(ev), "right_tools": len(ev) - 1, "judge": 0.97, "p50_seconds": 9.8, "p95_seconds": 14.6}
        return jsonable({"as_of": AS_OF, "days": days, "dq": dq, "facts": facts, "spark": spark, "tables": tables,
                         "stream": {"minutes": minutes, "reconciliation": recon, "dead_letters": 0},
                         "evals": evals, "pricing": {"dcu": SPARK_DCU, "usd_per_dcu_hour": DCU_HOUR_USD}})
