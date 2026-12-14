"""Inventory agent platform - Flask dashboard.

Pages (one HTML page, switched in the browser):
  Overview       the latest replayed day: sales, fill rate, reorders, briefing, live stream
  Product        one store-item: sales + forecast, stock, the DQN's decisions and Q-values
  Models         champion vs challenger, live accuracy, drift, policy A/B, agent evals
  Pipeline runs  Airflow run history (copied to BigQuery by a listener), per-day status
  How it works   architecture flowchart, detailed GCP view, data model

Plus "Ask the inventory agent": the LangGraph agent (agent/ package) running
inside this service, calling the private MCP server on Cloud Run for data.
Each question carries the page the visitor is looking at, the last 8 turns,
and is rate-limited per visitor (limits.py).

Local:  make dashboard-local          (fake data, http://localhost:8090)
Cloud:  make dashboard-deploy         (Cloud Run behind Firebase Hosting)
"""

from __future__ import annotations

import asyncio
import gzip
import os
import time
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, jsonify, render_template, request

from data import make_data
from limits import ChatLimiter

app = Flask(__name__)
app.json.sort_keys = False
# Static files carry ?v=<revision>, so browsers and the Firebase CDN may cache them.
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 7 * 24 * 3600
ASSET_VERSION = os.environ.get("K_REVISION") or str(int(time.time()))  # K_REVISION is set by Cloud Run
CHAT_TIMEOUT = int(os.environ.get("CHAT_TIMEOUT_SECONDS", 50))  # Firebase Hosting gives up at 60 s
MCP_SERVER_URL = os.environ.get("MCP_SERVER_URL", "")
AUTHOR = os.environ.get("DASHBOARD_AUTHOR", "Sai Nidumukkala")
CONTACT = os.environ.get("DASHBOARD_CONTACT", "sai.nidumukkala@outlook.com")
DEMO_VIDEO_URL = os.environ.get("DEMO_VIDEO_URL", "")  # e.g. an unlisted YouTube link
SHOTS_DIR = os.path.join(os.path.dirname(__file__), "static", "shots")


def screenshots() -> list[dict]:
    """PNG/JPG files in static/shots/ become the "Behind the scenes" gallery on
    the How it works page. File name -> caption: 01-airflow-grid.png -> "Airflow grid"."""
    if not os.path.isdir(SHOTS_DIR):
        return []
    out = []
    for name in sorted(os.listdir(SHOTS_DIR)):
        stem, ext = os.path.splitext(name)
        if ext.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            caption = stem.split("-", 1)[-1] if stem[:2].isdigit() else stem
            out.append({"file": f"shots/{name}", "caption": caption.replace("-", " ").replace("_", " ").capitalize()})
    return out

data = make_data()
limiter = ChatLimiter()
_gzip_cache: dict = {}
COMPRESSIBLE = ("text/", "application/json", "application/javascript", "image/svg+xml")


@app.after_request
def compress(response):
    """Gzip text responses (Plotly is 4.8 MB raw, about 1.4 MB gzipped)."""
    if response.direct_passthrough and request.path.startswith("/static/"):
        response.direct_passthrough = False
    if ("gzip" not in request.headers.get("Accept-Encoding", "") or response.status_code != 200
            or "Content-Encoding" in response.headers
            or not (response.mimetype or "").startswith(COMPRESSIBLE)):
        return response
    body = response.get_data()
    if len(body) < 1024:
        return response
    if request.path.startswith("/static/"):
        key = (request.path, len(body))
        if key not in _gzip_cache:
            _gzip_cache[key] = gzip.compress(body, compresslevel=6)
        packed = _gzip_cache[key]
    else:
        packed = gzip.compress(body, compresslevel=5)
    response.set_data(packed)
    response.headers["Content-Encoding"] = "gzip"
    response.headers["Content-Length"] = str(len(packed))
    response.vary.add("Accept-Encoding")
    return response


def chat_enabled() -> bool:
    return bool(MCP_SERVER_URL) and limiter.enabled


@app.errorhandler(ValueError)
@app.errorhandler(KeyError)
def bad_request(exc):
    return jsonify(error=str(exc).strip("'")), 400


# ---------------------------------------------------------------------- pages
@app.get("/")
def index():
    return render_template("index.html", v=ASSET_VERSION, agent_enabled=chat_enabled(),
                           author=AUTHOR, contact=CONTACT, shots=screenshots(), demo_video=DEMO_VIDEO_URL)


@app.get("/health")  # not /healthz: Cloud Run reserves some paths ending in "z"
def health():
    return {"status": "ok"}


@app.get("/api/warm")
def api_warm():
    """Fill the cache for every page's first view (called every 10 minutes by Cloud Scheduler).

    Cached results are reused, so a ping within the cache window costs no
    BigQuery at all; when they've expired, this request pays the slow queries
    instead of a visitor. The work happens INSIDE the request on purpose: Cloud
    Run only gives CPU while a request is open, so a background thread would stall.
    """
    started = time.time()
    stores = data.meta()["stores"]
    calls = [data.overview, data.models, lambda: data.runs(14), lambda: data.engineering(30)]
    calls += [(lambda s=s: data.items(s)) for s in stores]
    with ThreadPoolExecutor(max_workers=6) as pool:  # the queries wait on BigQuery, not CPU
        list(pool.map(lambda f: f(), calls))
    return {"status": "ok", "seconds": round(time.time() - started, 2)}


# ---------------------------------------------------------------------- data API
@app.get("/api/meta")
def api_meta():
    return jsonify(data.meta() | {"agent_enabled": chat_enabled(), "agent_configured": bool(MCP_SERVER_URL),
                                  "chat": limiter.status(ChatLimiter.visitor_key(request))})


@app.get("/api/overview")
def api_overview():
    return jsonify(data.overview())


@app.get("/api/items")
def api_items():
    store = request.args.get("store", "CA_1")
    if store not in data.meta()["stores"]:
        raise ValueError("Unknown store")
    return jsonify(data.items(store))


@app.get("/api/product")
def api_product():
    store, item = request.args.get("store", ""), request.args.get("item", "")
    if store not in data.meta()["stores"]:
        raise ValueError("Unknown store")
    if not item.replace("_", "").isalnum() or len(item) > 40:
        raise ValueError("Unknown item")
    return jsonify(data.product(store, item))


@app.get("/api/models")
def api_models():
    return jsonify(data.models())


@app.get("/api/runs")
def api_runs():
    days = min(max(int(request.args.get("days", 14)), 1), 60)
    return jsonify(data.runs(days))


@app.get("/api/engineering")
def api_engineering():
    days = min(max(int(request.args.get("days", 30)), 7), 60)
    return jsonify(data.engineering(days))


# ---------------------------------------------------------------------- chat
def run_agent(question: str, history: list, context: dict) -> dict:
    """Ask the LangGraph agent (tools come from the MCP server). Kept in one
    function so tests can replace it without Gemini."""
    from inventory_agent.config import AgentConfig
    from inventory_agent.runner import ask

    result = asyncio.run(asyncio.wait_for(
        ask(question, AgentConfig(mcp_url=MCP_SERVER_URL), history=history, context=context),
        timeout=CHAT_TIMEOUT))
    return {"reply": result.answer,
            "tools": [{"name": t.name, "args": t.args, "error": t.error, "output": t.output[:1500]}
                      for t in result.tool_calls],
            "latency_seconds": result.latency_seconds}


@app.post("/api/chat")
def api_chat():
    body = request.get_json(force=True)
    question = (body.get("message") or "").strip()[:1500]
    if not question:
        raise ValueError("Empty message")
    history = [h for h in (body.get("history") or []) if isinstance(h, dict)][-8:]
    context = body.get("context") if isinstance(body.get("context"), dict) else {}
    if not MCP_SERVER_URL:
        return jsonify(error="The inventory agent isn't connected on this deployment (MCP_SERVER_URL is not set)."), 503
    ok, msg, remaining = limiter.check(ChatLimiter.visitor_key(request))
    if not ok:
        return jsonify(error=msg, limited=True), 429 if limiter.enabled else 503
    try:
        result = run_agent(question, history, context)
    except TimeoutError:
        return jsonify(error="The agent took too long to answer. Please try a narrower question."), 504
    except Exception as exc:  # noqa: BLE001 - shown to the visitor
        app.logger.exception("Agent call failed")
        return jsonify(error=f"Could not reach the agent: {exc}"), 502
    return jsonify(result | {"remaining": remaining})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8090)), debug=False)
