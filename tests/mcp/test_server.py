"""MCP tool tests: call the tools through the MCP layer (the same path an
agent uses), against the in-memory fake world."""
import asyncio
import json

import pytest

from mcp_server import server

EXPECTED_TOOLS = {
    "get_platform_status", "list_stores", "search_items", "get_sales_history",
    "get_inventory_status", "get_demand_forecast", "recommend_reorder",
    "list_reorder_alerts", "get_store_performance", "get_data_quality", "get_model_info",
}


def call(name, **args):
    """Call a tool via FastMCP and decode its JSON result."""
    result = asyncio.run(server.mcp.call_tool(name, args))
    # FastMCP returns (content blocks, structured result)
    content, structured = result if isinstance(result, tuple) else (result, None)
    if structured is not None:
        return structured.get("result", structured)
    return json.loads(content[0].text)


def test_all_tools_registered_and_read_only():
    tools = asyncio.run(server.mcp.list_tools())
    assert {t.name for t in tools} == EXPECTED_TOOLS
    for t in tools:
        assert t.annotations.readOnlyHint is True
        assert len(t.description) > 40, f"{t.name} needs a description the LLM can use"


def test_platform_status(fake_data):
    out = call("get_platform_status")
    assert out["latest_decision_date"] == fake_data.day.isoformat()
    assert out["data_quality"]["status"] == "PASS"


def test_recommend_reorder_explains_decision():
    out = call("recommend_reorder", store_id="ca_1", item_id="foods_3_090")
    assert out["store_id"] == "CA_1"
    assert set(out["q_values"]) >= {"Do nothing", "Large offshore order"}
    assert out["decision"]["order_units"] >= 0
    assert out["pipeline_decision_last_night"]["item_id"] == "FOODS_3_090"
    # The live re-run with no what-if must match last night's stored decision.
    assert out["decision"]["action"] == out["pipeline_decision_last_night"]["action"]


def test_what_if_empty_shelf_forces_domestic_order():
    out = call("recommend_reorder", store_id="CA_1", item_id="FOODS_3_090", on_hand_override=0)
    assert out["inputs"]["what_if"] is True
    assert out["decision"]["supplier"] == "domestic"
    assert out["decision"]["order_units"] > 0


def test_severe_scenario_accepted():
    out = call("recommend_reorder", store_id="CA_2", item_id="FOODS_3_586", scenario="severe")
    assert out["scenario"] == "severe"


@pytest.mark.parametrize("args,msg", [
    ({"store_id": "CA1", "item_id": "FOODS_3_090"}, "Invalid store_id"),
    ({"store_id": "CA_1", "item_id": "x; DROP TABLE"}, "Invalid item_id"),
    ({"store_id": "CA_1", "item_id": "FOODS_3_090", "scenario": "apocalypse"}, "scenario must be"),
])
def test_bad_inputs_get_actionable_errors(args, msg):
    with pytest.raises(Exception, match=msg):
        call("recommend_reorder", **args)


def test_history_forecast_inventory_alerts():
    h = call("get_sales_history", store_id="CA_1", item_id="FOODS_3_090", days=14)
    assert h["summary"]["days"] == 14
    f = call("get_demand_forecast", store_id="CA_1", item_id="FOODS_3_090")
    assert len(f["daily"]) == 28 and f["method"] in {"lightgbm", "weekday_profile", "moving_average"}
    inv = call("get_inventory_status", store_id="CA_1", item_id="FOODS_3_090")
    assert "actual_arrival_date" not in json.dumps(inv["open_orders"])  # simulator secret stays hidden
    alerts = call("list_reorder_alerts", limit=3)
    assert len(alerts["alerts"]) == 3
    assert call("search_items", text="foods_3")[0]["item_id"] == "FOODS_3_090"


def test_model_info():
    info = call("get_model_info")
    assert info["replenishment_policy"]["model_version"] == "v4b-seed3"
    assert info["suppliers"]["offshore"]["lead_time_days"] == 18
