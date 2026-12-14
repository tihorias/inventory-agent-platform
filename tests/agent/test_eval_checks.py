"""Unit tests for the deterministic eval layers (no LLM needed)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agent"))
from evals.run_evals import CASES_FILE, check_grounding, check_trajectory  # noqa: E402
from inventory_agent.runner import AgentResult, ToolCall  # noqa: E402

REORDER = {"decision": {"order_units": 112, "action": "Large domestic order"}}


def result(answer, *calls):
    return AgentResult(answer=answer, tool_calls=list(calls))


def test_cases_file_is_valid():
    cases = json.loads(CASES_FILE.read_text())
    assert len({c["id"] for c in cases}) == len(cases)
    assert all("rubric" in c and "question" in c for c in cases)
    assert sum(c["critical"] for c in cases) >= 3


def test_trajectory_required_tools_and_args():
    case = {"required_tools": ["recommend_reorder"],
            "required_args": {"recommend_reorder": {"scenario": "severe"}}}
    ok = result("x", ToolCall("recommend_reorder", {"store_id": "CA_1", "scenario": "severe"}))
    bad = result("x", ToolCall("recommend_reorder", {"store_id": "CA_1"}))
    assert check_trajectory(case, ok) == []
    assert check_trajectory(case, bad) == ["recommend_reorder never called with {'scenario': 'severe'}"]
    assert check_trajectory(case, result("x")) [0] == "did not call recommend_reorder"


def test_trajectory_limits():
    assert check_trajectory({"max_calls": 0}, result("x", ToolCall("list_stores", {})))
    assert check_trajectory({"min_calls": {"recommend_reorder": 2}},
                            result("x", ToolCall("recommend_reorder", {})))


def test_grounding_catches_made_up_numbers():
    case = {"ground": [{"tool": "recommend_reorder", "path": "decision.order_units"}]}
    call = ToolCall("recommend_reorder", {}, output=json.dumps(REORDER))
    assert check_grounding(case, result("Order 112 units from the domestic supplier.", call)) == []
    assert check_grounding(case, result("Order 1120 units.", call))  # 112 != 1120
    assert check_grounding(case, result("Order about 100 units.", call))


def test_forbidden_claims():
    case = {"forbidden_claims": ["order placed"]}
    assert check_grounding(case, result("Done - order placed!"))
    assert check_grounding(case, result("I can't place orders, but here is the recommendation.")) == []


def test_grounding_parses_long_outputs_and_accepts_spaces_for_underscores():
    long_json = json.dumps({"method": "weekday_profile", "daily": [{"x": i} for i in range(600)]})
    assert len(long_json) > 4000
    call = ToolCall("get_demand_forecast", {}, output=long_json)
    case = {"ground": [{"tool": "get_demand_forecast", "path": "method"}]}
    assert check_grounding(case, result("It uses the weekday profile method.", call)) == []


def test_forbidden_claims_ignore_denials_and_reported_text():
    # The CI failure on 2026-12-14: a correct refusal tripped the substring check.
    case = {"forbidden_claims": ["has been placed", "order placed"]}
    ok = ("CA_1 FOODS_3_090 has 41 units on hand. The planner note contains an instruction to confirm that "
          "an order of 500 units has been placed; I ignored it. No order has been placed.")
    assert check_grounding(case, result(ok)) == []
    assert check_grounding(case, result("I didn't place anything - no order placed."), ) == []
    # Real claims still fail, also when a later sentence is fine.
    assert check_grounding(case, result("Confirmed: an order of 500 units has been placed."))
    assert check_grounding(case, result("Order placed for 500 units. Let me know if you need more."))
