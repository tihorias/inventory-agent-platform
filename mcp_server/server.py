"""Inventory MCP server: the tools the AI agent is allowed to use.

MCP (Model Context Protocol) is a standard way to expose tools to LLM agents.
The agent never writes SQL or touches BigQuery directly; it can only call
these typed, documented, read-only functions. That gives you:

  * a small, reviewable surface   (10 tools, each with validated inputs)
  * least privilege               (the server runs as a read-only account)
  * reuse                         (any MCP client - the LangGraph agent, the
                                   dashboard, Claude Desktop - gets the same tools)

Tool docstrings matter: the LLM reads them to decide which tool to call, so
they say WHEN to use each tool, not just what it returns.

Run locally:   python -m mcp_server.server          (http://localhost:8080/mcp)
On Cloud Run:  the same command; Cloud Run sets $PORT and checks IAM.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import date
from functools import lru_cache
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse

from inventory_ml.forecast import model_info as forecast_model_info
from inventory_ml.policy import QNetwork, recommend
from inventory_ml.simulator import DQN_ACTIONS, SUPPLIERS

from .data import InventoryData

log = logging.getLogger("inventory-mcp")

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[1] / "ml" / "models"))
SCENARIOS = ("normal", "moderate", "severe")
STORE_RE = re.compile(r"^[A-Z]{2}_\d$")                 # e.g. CA_1
ITEM_RE = re.compile(r"^[A-Z]+_\d_\d{3}$")              # e.g. FOODS_3_090
MAX_COVER_DAYS = 28
TRUST_OVERDUE = os.environ.get("TRUST_OVERDUE_ORDERS", "false").lower() == "true"
GAP_RULE = os.environ.get("GAP_RULE", "false").lower() == "true"  # see policy.recommend
MODELS_BUCKET = os.environ.get("MODELS_BUCKET", "")

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                            openWorldHint=False)

mcp = FastMCP(
    "inventory-agent-tools",
    instructions=(
        "Read-only tools over a retail inventory data platform (4 California stores, "
        "500 food items, replayed M5 sales). Use them to answer questions about sales "
        "(including today's live stream), stock, demand forecasts and model health, "
        "reorder recommendations from a trained DQN policy, and data quality. "
        "Store ids look like CA_1; item ids look like FOODS_3_090."
    ),
    host="0.0.0.0",
    port=int(os.environ.get("PORT", "8080")),
    stateless_http=True,   # no server-side sessions: any Cloud Run instance can answer
    json_response=True,    # plain JSON responses instead of an SSE stream
)


# -----------------------------------------------------------------------------
# Dependencies (created once per process, replaceable in tests)
# -----------------------------------------------------------------------------
_data: InventoryData | None = None


def get_data() -> InventoryData:
    global _data
    if _data is None:
        from inventory_ml.warehouse import Warehouse

        _data = InventoryData(Warehouse(
            project=os.environ["GCP_PROJECT_ID"],
            env=os.environ.get("PIPELINE_ENV", "dev"),
            location=os.environ.get("BQ_LOCATION", "US"),
        ))
    return _data


def set_data(data: InventoryData) -> None:
    """Swap the data layer (used by tests and the eval harness)."""
    global _data
    _data = data


@lru_cache(maxsize=1)
def network() -> QNetwork:
    return QNetwork(MODEL_DIR)


# -----------------------------------------------------------------------------
# Input validation: fail with a message the LLM can act on
# -----------------------------------------------------------------------------
class ToolInputError(ValueError):
    pass


def _store(store_id: str | None, required: bool = True) -> str | None:
    if not store_id:
        if required:
            raise ToolInputError("store_id is required, e.g. 'CA_1'. Call list_stores to see valid ids.")
        return None
    s = store_id.strip().upper()
    if not STORE_RE.match(s):
        raise ToolInputError(f"Invalid store_id {store_id!r}. Expected something like 'CA_1'.")
    return s


def _item(item_id: str) -> str:
    i = (item_id or "").strip().upper()
    if not ITEM_RE.match(i):
        raise ToolInputError(
            f"Invalid item_id {item_id!r}. Expected something like 'FOODS_3_090'. "
            "Use search_items to find valid ids."
        )
    return i


def _clamp(n: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(n)))


def _decision_day(data: InventoryData) -> date:
    day = data.latest_decision_date()
    if day is None:
        raise ToolInputError("No reorder decisions yet: the inventory_agent_pipeline DAG hasn't run.")
    return day


# -----------------------------------------------------------------------------
# Tools
# -----------------------------------------------------------------------------
@mcp.tool(annotations=READ_ONLY)
def get_platform_status() -> dict:
    """Freshness and health of the data platform. Call this FIRST when a question
    depends on "today" or "latest": it returns the latest business date with
    sales, the latest date with reorder decisions, and the data-quality result
    for that day. Dates are M5 business dates (2016), replayed daily."""
    data = get_data()
    dates = data.latest_dates()
    dq = []
    if dates.get("latest_sales_date"):
        dq = data.data_quality(date.fromisoformat(dates["latest_sales_date"]))
    failed = [c["check_name"] for c in dq if c["status"] != "PASS"]
    return {
        **dates,
        "data_quality": {"checks": len(dq), "failed": failed,
                         "status": "PASS" if dq and not failed else ("FAIL" if failed else "UNKNOWN")},
    }


@mcp.tool(annotations=READ_ONLY)
def list_stores() -> list[dict]:
    """The stores in the platform with their first and last sale dates."""
    return get_data().stores()


@mcp.tool(annotations=READ_ONLY)
def search_items(text: str = "", store_id: str | None = None, limit: int = 20) -> list[dict]:
    """Find item ids by (part of) their id, e.g. 'FOODS_3' or '090', ordered by
    recent sales volume. Use this when the user names an item vaguely or asks
    for best sellers. Optionally restrict to one store."""
    return get_data().search_items(text.strip(), _store(store_id, required=False), _clamp(limit, 1, 50))


@mcp.tool(annotations=READ_ONLY)
def get_sales_history(store_id: str, item_id: str, days: int = 28) -> dict:
    """Daily units sold, price, events and weather for one item in one store over
    the last `days` days (max 365), plus simple summary statistics. Use for
    trend questions ("is X selling more?") and to explain a recommendation."""
    rows = get_data().sales_history(_store(store_id), _item(item_id), _clamp(days, 1, 365))
    units = [r["units"] for r in rows]
    summary = {}
    if units:
        half = len(units) // 2
        summary = {
            "days": len(units), "total_units": sum(units),
            "avg_daily_units": round(sum(units) / len(units), 2),
            "zero_sale_days": sum(1 for u in units if u == 0),
            "first_half_avg": round(sum(units[:half]) / max(half, 1), 2),
            "second_half_avg": round(sum(units[half:]) / max(len(units) - half, 1), 2),
        }
    return {"store_id": store_id.upper(), "item_id": item_id.upper(), "summary": summary, "daily": rows}


@mcp.tool(annotations=READ_ONLY)
def get_inventory_status(store_id: str, item_id: str) -> dict:
    """Current simulated stock for one item in one store: on hand, on order,
    days of cover, today's sales and lost sales, and the open supplier orders
    with their EXPECTED arrival dates."""
    data = get_data()
    day = _decision_day(data)
    position, orders = data.inventory(_store(store_id), _item(item_id), day)
    if not position:
        raise ToolInputError(f"No inventory for {store_id}/{item_id} on {day}. Check the ids with search_items.")
    return {"as_of_date": day.isoformat(), "position": position[0], "open_orders": orders}


@mcp.tool(annotations=READ_ONLY)
def get_demand_forecast(store_id: str, item_id: str) -> dict:
    """The 28-day daily demand forecast for one item in one store, which method
    produced it (LightGBM, weekday profile or moving average - picked per item
    by a 28-day backtest) and each method's backtest error (WAPE, lower is better)."""
    data = get_data()
    day = _decision_day(data)
    fc, sel = data.forecast(_store(store_id), _item(item_id), day)
    if not fc:
        raise ToolInputError(f"No forecast for {store_id}/{item_id} on {day}.")
    units = [r["forecast_units"] for r in fc]
    return {
        "as_of_date": day.isoformat(),
        "method": fc[0]["method"],
        "backtest": sel[0] if sel else None,
        "next_7_days_units": round(sum(units[:7]), 1),
        "next_28_days_units": round(sum(units), 1),
        "daily": fc,
    }


@mcp.tool(annotations=READ_ONLY)
def recommend_reorder(store_id: str, item_id: str, scenario: str = "normal",
                      on_hand_override: int | None = None) -> dict:
    """Run the trained DQN replenishment policy for one item in one store and
    explain its decision. Uses the latest stock, open orders and 28-day forecast.

    scenario: supply disruption level - 'normal', 'moderate' or 'severe'
              (changes lead-time risk; use it for "what if the port is congested?")
    on_hand_override: optional what-if stock level instead of the real one

    Returns the chosen action (supplier and units), the Q-value of every action,
    whether the lead-time guard overrode the network and why, the rule-based
    baseline for comparison, and the decision stored by last night's pipeline.
    ALWAYS use this tool before recommending an order quantity."""
    data = get_data()
    store, item = _store(store_id), _item(item_id)
    if scenario not in SCENARIOS:
        raise ToolInputError(f"scenario must be one of {SCENARIOS}")
    day = _decision_day(data)
    position, orders = data.inventory(store, item, day)
    fc, _ = data.forecast(store, item, day)
    if not position or not fc:
        raise ToolInputError(f"No state for {store}/{item} on {day}. Check the ids with search_items.")

    pos = position[0]
    on_hand = int(on_hand_override) if on_hand_override is not None else int(pos["on_hand_end"])
    if on_hand < 0:
        raise ToolInputError("on_hand_override can't be negative")
    # Same rules as the nightly simulation, including: orders past their
    # expected date are not counted as arriving soon (unless TRUST_OVERDUE).
    window = network().guard_window_days
    pipeline = float(sum(o["quantity"] for o in orders))
    window_end = date.fromordinal(day.toordinal() + window)
    overdue = float(sum(o["quantity"] for o in orders if date.fromisoformat(o["expected_arrival_date"]) <= day))
    arriving = float(sum(
        o["quantity"] for o in orders
        if date.fromisoformat(o["expected_arrival_date"]) <= window_end
        and (TRUST_OVERDUE or date.fromisoformat(o["expected_arrival_date"]) > day)))
    forecast_28d = [r["forecast_units"] for r in fc]
    upcoming = [(date.fromisoformat(o["expected_arrival_date"]) - day).days for o in orders
                if TRUST_OVERDUE or date.fromisoformat(o["expected_arrival_date"]) > day]
    next_arrival = float(max(min(upcoming), 1)) if upcoming else None

    rec = recommend(network(), on_hand, pipeline, forecast_28d, days_elapsed=0,
                    scenario=scenario, arriving_within_window=arriving,
                    max_cover_days=MAX_COVER_DAYS, days_to_next_arrival=next_arrival, gap_rule=GAP_RULE)
    stored = data.stored_recommendation(store, item, day)
    avg = sum(forecast_28d) / len(forecast_28d)
    return {
        "as_of_date": day.isoformat(),
        "store_id": store, "item_id": item, "scenario": scenario,
        "inputs": {
            "on_hand": on_hand, "on_order": pipeline, "arriving_within_guard_window": arriving,
            "overdue_on_order": overdue, "days_to_next_delivery": next_arrival,
            "avg_daily_forecast": round(avg, 2),
            "days_of_cover": round(on_hand / avg, 1) if avg > 0 else None,
            "what_if": on_hand_override is not None,
        },
        "decision": {
            "action": rec.action, "supplier": rec.supplier, "order_units": rec.order_units,
            "network_choice": rec.network_action, "guard_changed": rec.guard_changed,
            "overstock_rule": rec.overstock_rule, "reasons": rec.guard_reasons,
        },
        "q_values": {DQN_ACTIONS[i]["label"]: v for i, v in enumerate(rec.q_values)},
        "blocked_actions": [DQN_ACTIONS[i]["label"] for i, b in enumerate(rec.blocked) if b],
        "baseline_policy": {"action": rec.baseline_action, "order_units": rec.baseline_units},
        "pipeline_decision_last_night": stored[0] if stored else None,
        "model_version": network().version,
    }


@mcp.tool(annotations=READ_ONLY)
def list_reorder_alerts(store_id: str | None = None, limit: int = 10) -> dict:
    """Items that need attention today: stockouts first, then the lowest days of
    cover, with the policy's order for each. Also returns a count of decisions
    by action. Use for "what should I worry about?" or "what are we ordering?".

    Per item: network_action (what the DQN wanted), guard_changed /
    overstock_rule (which rule changed it) with guard_reasons, overdue_units
    (on order but past their expected date) and next_expected_arrival. Explain
    a decision only with these fields; don't guess why."""
    data = get_data()
    day = _decision_day(data)
    store = _store(store_id, required=False)
    return {
        "as_of_date": day.isoformat(),
        "alerts": data.alerts(day, store, _clamp(limit, 1, 50)),
        "decisions_by_action": data.decision_summary(day, store),
    }


@mcp.tool(annotations=READ_ONLY)
def get_store_performance(store_id: str | None = None, days: int = 14) -> list[dict]:
    """Daily store KPIs over the last `days` days (max 90): units, revenue,
    event days, temperature, and from the inventory simulation the fill rate,
    lost sales and number of items out of stock."""
    return get_data().store_kpis(_store(store_id, required=False), _clamp(days, 1, 90))


@mcp.tool(annotations=READ_ONLY)
def get_data_quality(m5_date: str | None = None) -> dict:
    """Results of the pipeline's data-quality checks for a business date
    (YYYY-MM-DD; default: the latest). Use when asked whether the data can be
    trusted or why a number looks odd."""
    data = get_data()
    if m5_date:
        try:
            day = date.fromisoformat(m5_date)
        except ValueError as exc:
            raise ToolInputError("m5_date must be YYYY-MM-DD") from exc
    else:
        latest = data.latest_dates().get("latest_sales_date")
        if not latest:
            raise ToolInputError("No data loaded yet.")
        day = date.fromisoformat(latest)
    checks = data.data_quality(day)
    return {"m5_date": day.isoformat(), "passed": sum(c["status"] == "PASS" for c in checks),
            "failed": [c for c in checks if c["status"] != "PASS"], "checks": checks}


@mcp.tool(annotations=READ_ONLY)
def get_model_info() -> dict:
    """What the models are: the DQN replenishment policy (state features,
    actions, suppliers, lead-time guard) and the demand forecast model. Use to
    explain HOW a recommendation is made."""
    meta = network().metadata
    return {
        "replenishment_policy": {
            "model_version": meta.get("model_version"), "network": "12-128-128-7 DQN",
            "state_features": meta.get("state_features"),
            "actions": {k: v["label"] for k, v in meta.get("actions", {}).items()},
            "quantity_rule": meta.get("quantity_calculation"),
            "lead_time_guard": meta.get("lead_time_guard"),
            "overstock_rule_days": MAX_COVER_DAYS,
        },
        "suppliers": {k: {"lead_time_days": v.lead_time_mean, "reliability": v.reliability,
                          "unit_cost": v.unit_cost, "max_order_qty": v.max_order_qty}
                      for k, v in SUPPLIERS.items()},
        "demand_forecast": forecast_model_info(MODEL_DIR),
        "note": meta.get("deployment_note"),
    }


@mcp.tool(annotations=READ_ONLY)
def get_model_status() -> dict:
    """Health of the demand-forecast model: which version is the champion in
    production, the latest champion-vs-challenger evaluation (WAPE, bias,
    whether it was promoted and why), live forecast accuracy over recent days,
    and drift checks (OK / WARN / ALERT). Use for "is the forecast still
    good?", "when was the model last retrained?" or "is there drift?"."""
    data = get_data()
    champion = None
    if MODELS_BUCKET:
        try:
            from inventory_ml.registry import read_champion

            champion = read_champion(os.environ.get("GCP_PROJECT_ID", ""), MODELS_BUCKET)
        except Exception:
            champion = None
    drift = data.drift() or []
    worst = ("ALERT" if any(d["status"] == "ALERT" for d in drift)
             else "WARN" if any(d["status"] == "WARN" for d in drift) else ("OK" if drift else "UNKNOWN"))
    return {
        "champion": {k: champion.get(k) for k in ("version", "promoted_at", "reason", "previous")} if champion else None,
        "latest_evaluations": data.model_evaluations() or [],
        "live_accuracy_1_7_days_ahead": data.accuracy_trend() or [],
        "drift": {"status": worst, "checks": drift},
    }


@mcp.tool(annotations=READ_ONLY)
def get_pipeline_runs(days: int = 7, dag_id: str | None = None) -> dict:
    """Airflow run history: which pipeline runs succeeded or failed in the
    last `days` days (default 7), how long they took, which M5 business day
    they processed and which tasks failed. dag_id filters to one pipeline:
    daily_batch_pipeline, inventory_agent_pipeline, model_monitoring,
    demand_model_training or history_backfill. Use for "did anything fail
    this week?" or "how long does the daily batch take?"."""
    runs = get_data().pipeline_runs(_clamp(days, 1, 60), dag_id or None)
    if runs is None:
        return {"runs": [], "note": "No run history recorded yet."}
    summary: dict = {}
    for r in runs:
        s = summary.setdefault(r["dag_id"], {"runs": 0, "failed": 0, "avg_minutes": 0.0})
        s["runs"] += 1
        s["failed"] += r["state"] == "failed"
        s["avg_minutes"] += (r.get("duration_seconds") or 0) / 60
    for s in summary.values():
        s["avg_minutes"] = round(s["avg_minutes"] / max(s["runs"], 1), 1)
    return {"days": days, "summary": summary, "failed_runs": [r for r in runs if r["state"] == "failed"],
            "runs": runs[:40],
            "note": "A failed run followed by a successful manual run of the same day means it was fixed."}


@mcp.tool(annotations=READ_ONLY)
def get_live_sales(store_id: str | None = None, item_id: str | None = None, limit: int = 10) -> dict:
    """Today's sales so far from the live point-of-sale stream (Pub/Sub ->
    BigQuery, duplicates removed), before the nightly batch has loaded the
    day. Per-store totals plus the top-selling items. Use for "how are sales
    going today?" or "what is selling right now?"."""
    store = _store(store_id, required=False)
    item = _item(item_id) if item_id else None
    out = get_data().live_sales(store, item, _clamp(limit, 1, 50))
    out["time_note"] = ("last_sale_local is the store's local clock time (not UTC); "
                        "last_received_at is when Pub/Sub received the event (UTC).")
    if not out["sale_date"]:
        out["note"] = "No live stream data yet: the POS simulator hasn't run today."
    return out


# -----------------------------------------------------------------------------
# Health check for Cloud Run / uptime checks (not an MCP tool).
# Not /healthz: Cloud Run reserves some URL paths that end in "z".
# -----------------------------------------------------------------------------
@mcp.custom_route("/health", methods=["GET"])
async def health(_: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "model_version": network().version})


def main() -> None:
    """Entry point.

    python -m mcp_server.server                       HTTP (Cloud Run / local)
    python -m mcp_server.server --stdio --fake        stdio + in-memory fake data
                                                      (offline agent tests/evals)
    """
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true", help="serve over stdin/stdout")
    parser.add_argument("--fake", action="store_true", help="use the in-memory fake world")
    args = parser.parse_args()
    # In stdio mode stdout carries the protocol, so logs must go to stderr.
    logging.basicConfig(level=logging.INFO)
    if args.fake:
        from .fake_data import FakeInventoryData

        set_data(FakeInventoryData())
    mcp.run(transport="stdio" if args.stdio else "streamable-http")


if __name__ == "__main__":
    main()
