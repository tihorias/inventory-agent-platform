"""Dashboard: every page and API on the fake world, the chat's guards, and
the BigQuery helpers. No cloud and no Gemini needed."""
import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "dashboard"), str(ROOT / "agent")]


@pytest.fixture()
def app_module(monkeypatch):
    monkeypatch.setenv("DASHBOARD_DATA", "fake")
    monkeypatch.setenv("MCP_SERVER_URL", "fake")
    monkeypatch.setenv("CHAT_LIMIT_PER_VISITOR_HOUR", "3")
    for name in ("app", "data", "fake", "limits"):
        sys.modules.pop(name, None)
    return importlib.import_module("app")


@pytest.fixture()
def client(app_module):
    return app_module.app.test_client()


def test_page_has_nav_footer_and_chat(client):
    html = client.get("/").get_data(as_text=True)
    for text in ("Overview", "Pipeline runs", "How it works", "Ask the inventory agent",
                 "Show detailed architecture", "Show data model"):
        assert text in html
    assert ("Developed by Sai Nidumukkala. For any questions, please contact "
            '<a href="mailto:sai.nidumukkala@outlook.com">sai.nidumukkala@outlook.com</a>') in html


@pytest.mark.parametrize("path", ["/health", "/api/meta", "/api/overview", "/api/items?store=CA_2",
                                  "/api/product?store=CA_1&item=FOODS_3_090", "/api/models", "/api/runs?days=7",
                                  "/api/engineering?days=30"])
def test_every_api_answers(client, path):
    r = client.get(path)
    assert r.status_code == 200, r.get_data(as_text=True)
    assert r.get_json()


def test_overview_and_runs_shape(client):
    o = client.get("/api/overview").get_json()
    assert o["as_of"] == "2016-03-15" and o["alerts"] and o["briefing"]["briefing"]
    r = client.get("/api/runs?days=14").get_json()
    failed = [x for x in r["runs"] if x["state"] == "failed"]
    assert failed and any(x["run_type"] == "manual" and x["m5_date"] == failed[0]["m5_date"] for x in r["runs"])
    # The replay has no gaps even though Airflow was off on some days.
    days = sorted({d["m5_date"] for d in r["daily"]})
    from datetime import date
    gaps = [(date.fromisoformat(b) - date.fromisoformat(a)).days for a, b in zip(days, days[1:])]
    assert set(gaps) == {1}


@pytest.mark.parametrize("path", ["/api/items?store=XX_9", "/api/product?store=XX_9&item=FOODS_3_090",
                                  "/api/product?store=CA_1&item=DROP%20TABLE", "/api/product?store=CA_1&item=FOODS_9_999"])
def test_bad_input_is_a_400(client, path):
    assert client.get(path).status_code == 400


def test_chat_sends_question_history_and_page(client, app_module, monkeypatch):
    seen = {}

    def fake_agent(question, history, context):
        seen.update(question=question, history=history, context=context)
        return {"reply": "CA_1 should order 175 units.", "tools": [{"name": "recommend_reorder", "args": {}, "error": False,
                                                                   "output": "{}"}], "latency_seconds": 1.2}

    monkeypatch.setattr(app_module, "run_agent", fake_agent)
    history = [{"role": "user", "content": f"q{i}"} for i in range(12)]
    r = client.post("/api/chat", json={"message": "  Should I order?  ", "history": history,
                                       "context": {"page": "Product", "store_id": "CA_1"}})
    body = r.get_json()
    assert r.status_code == 200 and body["reply"].startswith("CA_1") and body["tools"][0]["name"] == "recommend_reorder"
    assert seen["question"] == "Should I order?" and len(seen["history"]) == 8 and seen["context"]["page"] == "Product"
    assert body["remaining"] == 2


def test_chat_is_rate_limited_per_visitor(client, app_module, monkeypatch):
    monkeypatch.setattr(app_module, "run_agent", lambda *a: {"reply": "ok", "tools": [], "latency_seconds": 0})
    codes = [client.post("/api/chat", json={"message": "hi"}, headers={"X-Forwarded-For": "1.2.3.4"}).status_code
             for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    other = client.post("/api/chat", json={"message": "hi"}, headers={"X-Forwarded-For": "5.6.7.8"})
    assert other.status_code == 200


def test_chat_off_without_mcp(monkeypatch):
    monkeypatch.setenv("DASHBOARD_DATA", "fake")
    monkeypatch.delenv("MCP_SERVER_URL", raising=False)
    for name in ("app", "data", "fake", "limits"):
        sys.modules.pop(name, None)
    app = importlib.import_module("app")
    c = app.app.test_client()
    assert c.get("/api/meta").get_json()["agent_enabled"] is False
    assert c.post("/api/chat", json={"message": "hi"}).status_code == 503
    assert c.post("/api/chat", json={"message": "  "}).status_code == 400


def test_agent_errors_become_502(client, app_module, monkeypatch):
    def boom(*a):
        raise RuntimeError("MCP server unreachable")

    monkeypatch.setattr(app_module, "run_agent", boom)
    r = client.post("/api/chat", json={"message": "hi"})
    assert r.status_code == 502 and "MCP server unreachable" in r.get_json()["error"]


def test_helpers():
    import data

    assert data.parse_q_values("-1.5,2,3.25") == [-1.5, 2.0, 3.25] and data.parse_q_values("") is None
    assert data.worst_status(["OK", "WARN"]) == "WARN" and data.worst_status([]) == "UNKNOWN"
    assert data.worst_status(["OK", "ALERT", "WARN"]) == "ALERT"

    class Thing:
        calls = 0

        @data.cached
        def value(self, x):
            Thing.calls += 1
            return x * 2

    t = Thing()
    assert t.value(2) == 4 and t.value(2) == 4 and Thing.calls == 1


def test_run_agent_end_to_end_with_scripted_model(app_module, monkeypatch):
    """The real chat path: Flask helper -> LangGraph agent -> MCP server (fake
    world over stdio), with a scripted model standing in for Gemini."""
    import uuid

    from langchain_core.messages import AIMessage

    import inventory_agent.runner as runner
    sys.path.insert(0, str(ROOT / "tests" / "agent"))
    from test_graph import ScriptedModel

    script = [AIMessage(content="", tool_calls=[{"name": "recommend_reorder", "id": uuid.uuid4().hex,
                                                 "args": {"store_id": "CA_1", "item_id": "FOODS_3_090"}}]),
              AIMessage("Order it from the domestic supplier.")]
    monkeypatch.setattr(runner, "build_llm", lambda cfg: ScriptedModel(script=script))
    out = app_module.run_agent("Should I reorder this?", [{"role": "user", "content": "hi"}],
                               {"page": "Product", "store_id": "CA_1", "item_id": "FOODS_3_090"})
    assert out["reply"] == "Order it from the domestic supplier."
    assert out["tools"][0]["name"] == "recommend_reorder" and "order_units" in out["tools"][0]["output"]


def test_bigquery_queries_run_against_a_stub_client(monkeypatch):
    """Runs every BigQueryData method against a stand-in client: checks the
    Python around the SQL (parameters, empty results) and that every query on
    a big table filters on its partition column."""
    import datetime as dt
    import types

    import data

    sqls = []

    class Row(dict):
        def items(self):
            return super().items()

    class Job:
        def __init__(self, rows):
            self.rows = rows

        def result(self):
            return self.rows

    class Client:
        def query(self, sql, job_config=None):
            sqls.append(sql)
            if "MAX(sale_date) AS d" in sql:
                return Job([Row(d=dt.date(2016, 3, 15))])
            if "dim_store" in sql:
                return Job([Row(store_id="CA_1")])
            if "fct_daily_sales" in sql and "units, sell_price" in sql:
                return Job([Row(sale_date=dt.date(2016, 3, 15), units=3, sell_price=1.0, is_event_day=False,
                                temp_max_c=20.0)])
            return Job([])

    bq = types.SimpleNamespace(ScalarQueryParameter=lambda *a: a, QueryJobConfig=lambda **k: k)
    d = data.BigQueryData.__new__(data.BigQueryData)
    d.project, d.env, d._bq, d.client = "p", "dev", bq, Client()
    assert d.meta()["as_of"] == "2016-03-15"
    assert d.overview()["as_of"] == "2016-03-15"
    assert d.items("CA_1") == []
    assert d.product("CA_1", "FOODS_3_090")["sales"]
    assert d.models()["champion"] == "v1"
    assert d.runs(7) == {"runs": [], "tasks": [], "daily": []}
    monkeypatch.setattr(data, "dead_letter_backlog", lambda project: 0)
    eng = d.engineering(30)
    assert eng["tables"] == [] and eng["stream"]["dead_letters"] == 0 and eng["evals"] is None
    assert any("__TABLES__" in q for q in sqls) and any("INFORMATION_SCHEMA.PARTITIONS" in q for q in sqls)
    assert any("dev_silver.__TABLES__" in q for q in sqls)   # silver (BigLake) is listed too
    partitioned = {"fct_daily_sales": "sale_date", "agg_daily_store_sales": "sale_date", "inventory_position": "as_of_date",
                   "reorder_recommendations": "as_of_date", "demand_forecast": "as_of_date", "pipeline_runs": "start_time",
                   "task_runs": "start_time", "forecast_accuracy": "as_of_date", "drift_metrics": "as_of_date",
                   "dq_results": "m5_date", "stream_reconciliation": "m5_date"}
    for sql in sqls:
        for table, col in partitioned.items():
            if f".{table}`" in sql:
                assert col in sql, f"{table} queried without its partition column:\n{sql}"


def test_screenshot_gallery_appears_when_images_exist(app_module, monkeypatch, tmp_path):
    (tmp_path / "01-airflow-grid.png").write_bytes(b"\x89PNG")
    (tmp_path / "notes.txt").write_text("ignored")
    monkeypatch.setattr(app_module, "SHOTS_DIR", str(tmp_path))
    monkeypatch.setattr(app_module, "DEMO_VIDEO_URL", "https://example.com/demo")
    assert app_module.screenshots() == [{"file": "shots/01-airflow-grid.png", "caption": "Airflow grid"}]
    html = app_module.app.test_client().get("/").get_data(as_text=True)
    assert "Behind the scenes" in html and "Watch the demo" in html and "01-airflow-grid.png" in html


def test_engineering_panels_have_what_the_page_needs(client):
    e = client.get("/api/engineering?days=30").get_json()
    days = {d["m5_date"] for d in e["dq"]}
    per_day = len(e["dq"]) // len(days)
    assert per_day == 21                      # 14 Spark gate checks + 7 agent output checks
    assert all(r["est_cost_usd"] >= 0 for r in e["spark"]) and e["pricing"]["dcu"] == 12
    fct = next(t for t in e["tables"] if t["table"] == "fct_daily_sales")
    assert fct["partitioned_by"] == "sale_date" and fct["clustered_by"] == "store_id, item_id"
    assert e["stream"]["minutes"] and e["stream"]["reconciliation"][0]["status"] == "MATCH"


def test_spark_cost_estimate():
    import data

    assert data.spark_cost(3600) == 0.72      # 1 hour x 12 DCU x $0.06
    assert data.spark_cost(0) == 0


def test_warm_fills_the_cache(client):
    r = client.get("/api/warm")
    assert r.status_code == 200 and r.get_json()["status"] == "ok"
    # Pages still answer normally afterwards.
    assert client.get("/api/overview").status_code == 200
