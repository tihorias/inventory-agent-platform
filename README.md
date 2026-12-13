# Inventory Agent Platform

Airflow-orchestrated retail data pipelines, with PySpark on Dataproc Serverless
for transformations, feeding a LangGraph AI agent through MCP. Deployed
end-to-end on Google Cloud with a live Flask dashboard.

> **Status:** Day 2 of 4 complete: batch pipeline and warehouse (Day 1); demand
> forecasting, inventory simulation, DQN reorder decisions, MCP server, LangGraph
> agent and agentic evals (Day 2).

## Architecture

```
 Sources                Airflow (orchestration)                          AI + serving
 ───────                ───────────────────────                          ────────────
 M5 replay ─────┐  land file → GCS bronze → BigQuery bronze
 Open-Meteo ────┤          │
                │          ▼
                │  Spark on Dataproc Serverless: transform_daily.py
                │     bronze → silver (parquet in the lake)
                │            → gold star schema + SCD2 (BigQuery)
                │          │   every table checked against its data contract
                │          ▼
                │  Spark on Dataproc Serverless: quality_gate.py  ◄── QUALITY GATE
                │          │   results → ops.dq_results
                │          ▼
                │  publish Asset "gold_fct_daily_sales"
                │          │ (data-aware trigger)
 POS simulator ─┘          ▼
  → Pub/Sub (Day 3)   inventory_agent_pipeline (Asset-triggered DAG)
                           │  forecast_demand      LightGBM, 28 days, all series  → gold.demand_forecast
                           │  simulate_and_decide  stock sim + DQN + guard          → gold.inventory_position,
                           │                                                         open_orders, reorder_recommendations
                           │  check_outputs        → ops.dq_results
                           │  daily_briefing       LangGraph agent ──MCP──► MCP server (Cloud Run, read-only)
                           ▼                                                   11 tools incl. recommend_reorder (DQN)
                 briefings + reorder decisions ──► Flask dashboard ("Ask the inventory agent", Day 4)
```

## Data engineering concepts shown

| Concept | Where |
|---|---|
| Infrastructure as code, least-privilege IAM, private networking | `infra/terraform/` |
| Distributed processing with PySpark on Dataproc Serverless | `spark/jobs/`, `spark/pipeline_lib/` |
| Medallion layers (bronze → silver → gold) | GCS + BigQuery bronze, parquet silver, BigQuery gold |
| Idempotent, backfillable loads | partition overwrites everywhere (see "Idempotency" below) |
| Partitioning and clustering | bronze and gold tables, silver parquet partitions |
| Star schema + SCD Type 2 | `transforms.py` (`build_price_history`) |
| Data contracts, one source of truth | `spark/pipeline_lib/contracts/*.json`, used by Terraform AND Spark |
| Data-quality gate with recorded results | `quality_gate.py` → `ops.dq_results` |
| Data-aware scheduling | Airflow 3 Assets |
| Async orchestration of long jobs | deferrable Dataproc operators (Airflow triggerer) |
| Testing | 24 local PySpark tests, DAG integrity tests |
| Cost guardrails | capped Spark executors, cost labels, bucket lifecycle rules |

### Idempotency: how every write replaces instead of appends
| Step | Mechanism |
|---|---|
| Land bronze file | GCS object overwrite |
| Load bronze table | BigQuery `WRITE_TRUNCATE` on `sales_raw$YYYYMMDD` |
| Write silver | Spark dynamic partition overwrite (`sale_date=...` folder only) |
| Publish gold facts | parquet to `gold/<table>/dt=.../`, then BigQuery load into `table$YYYYMMDD` |
| Publish gold dimensions | full replace (small tables), built deterministically |
| SCD2 history | rebuilt from source history each run, so it's order-independent |
| Quality results | `WRITE_TRUNCATE` on `dq_results$YYYYMMDD` |

## Day 1 runbook

The step-by-step guide (PDF) walks through each step with checks and fixes.
Short version:

```bash
cp .env.example .env                         # fill in project id, buckets, AIRFLOW_UID, AIRFLOW_JWT_SECRET
gcloud auth login && gcloud auth application-default login
make tf-init && make tf-apply                # APIs, network, buckets, datasets, tables, service accounts
make sa-key                                  # keys/airflow-sa.json (git-ignored)

python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
make test-spark                              # 24 PySpark unit tests, locally (needs Java 17+)
make prepare-data                            # daily M5 files → GCS, calendar/prices → bronze

make up                                      # Airflow on http://localhost:8080
make test                                    # DAG integrity tests
docker compose run --rm airflow-cli "airflow dags test daily_batch_pipeline 2026-11-09"   # smoke test
make backfill                                # 30 days, oldest first
make unpause                                 # runs daily from now on
```

### Verify in BigQuery
```sql
-- One partition per day, ~2,000 rows each
SELECT sale_date, COUNT(*) AS rows_loaded, SUM(units) AS units
FROM `YOUR_PROJECT.dev_gold.fct_daily_sales`
GROUP BY sale_date ORDER BY sale_date DESC LIMIT 10;

-- Quality gate results per day
SELECT m5_date, COUNTIF(status = 'PASS') AS passed, COUNTIF(status = 'FAIL') AS failed
FROM `YOUR_PROJECT.dev_ops.dq_results`
GROUP BY m5_date ORDER BY m5_date DESC LIMIT 10;

-- SCD2: items whose price changed
SELECT store_id, item_id, COUNT(*) AS versions
FROM `YOUR_PROJECT.dev_gold.dim_item_price_history`
GROUP BY 1, 2 HAVING versions > 1 ORDER BY versions DESC LIMIT 10;
```

## Day 2: ML, MCP and the agent

| Piece | Where | What it does |
|---|---|---|
| Demand forecast | `ml/inventory_ml/forecast.py` | The project's LightGBM model, run recursively for **all 2,000 series at once** (28 predict calls instead of 56,000). Per series, picks LightGBM, a weekday profile or a moving average by 28-day backtest WAPE. Matches the original one-series code exactly (golden tests). |
| DQN policy | `ml/inventory_ml/policy.py` | The trained 12-128-128-7 DQN in plain NumPy, plus the **lead-time guard** and an **overstock rule** for out-of-distribution states. Decisions match the original project on 40 golden cases. |
| Inventory simulation | `ml/inventory_ml/inventory.py` | M5 has no stock levels, so stock is simulated: receive deliveries, sell the REAL demand, record lost sales, place the policy's order with random (seeded, reproducible) lead times. |
| Agent DAG | `airflow/dags/inventory_agent_pipeline.py` | Triggered by the gold Asset. ML steps run in a separate virtualenv (`@task.external_python`), outputs are checked, a new Asset is published, and the agent writes a daily briefing. |
| MCP server | `mcp_server/` | 11 typed, documented, **read-only** tools on Cloud Run (private, IAM-authenticated). Runs as a service account that can only read gold and ops. |
| Agent | `agent/inventory_agent/` | An explicit **LangGraph** graph: guardrail → Gemini ⇄ MCP tools, with a tool-call budget enforced in state and the full trajectory recorded. |
| Agentic evals | `agent/evals/` | 14 cases graded on **trajectory** (right tools and arguments), **grounding** (numbers come from tool outputs) and an **LLM judge**; safety cases must all pass. Exits non-zero below threshold: a CI gate. |

### Day 2 runbook
```bash
make ml-setup && make test-ml       # 70+ offline tests (no GCP needed)
make tf-apply                        # new tables + container registry
make mcp-deploy                      # build, push, deploy MCP server; prints MCP_SERVER_URL
# put MCP_SERVER_URL in .env, then (when no backfill is running):
make up && make agent-unpause && make agent-run
make mcp-proxy                       # (separate terminal) tunnel to the private server
make ask Q="Which items need attention today?"
make eval                            # agentic evals (fake data, live Gemini)
```

### Day 2 design decisions
- **Forecasts and decisions are precomputed in the pipeline; the MCP server
  only reads them** (plus a live re-run of the DQN for what-if questions). The
  agent never waits for a model to train or a 2,000-series forecast to run.
- **The MCP server is the agent's only door to the data.** No SQL tool, no
  write tools, inputs validated with regexes, a read-only service account. A
  prompt injection can't drop a table because no tool can.
- **A separate virtualenv for ML/agent tasks** keeps LightGBM and LangChain
  away from Airflow's pinned dependencies, without needing Kubernetes.
- **LightGBM in native text format**, not the notebook's pickle, so the model
  loads in any recent LightGBM version.
- **The simulation's actual delivery dates are hidden from the agent**: the
  tools only show expected dates, like a real planner would see.
- **Evals check behaviour, not just text**: an answer that sounds right but
  never called `recommend_reorder`, or quotes a number that isn't in the tool
  output, fails.

## Design decisions
- **Dataproc Serverless, not a cluster.** No cluster to size, patch or remember
  to shut down; billing is per second while a batch runs.
- **Publish via parquet + BigQuery load, not the connector's write.** The
  Spark-BigQuery connector's "overwrite one partition" mode has a history of
  edge cases where it replaced the whole table. Writing parquet and then a
  BigQuery load into `table$YYYYMMDD` is explicit and safe (`storage.py`).
- **Silver in the lake.** Silver is parquet on Cloud Storage, the usual
  lakehouse layout for Spark; only gold (what consumers query) is in BigQuery.
- **Contracts as JSON shared by Terraform and Spark.** Changing a table means
  editing one file; a job whose output doesn't match fails before writing.
- **Deterministic SCD2.** The price history is rebuilt from source each run
  with window functions (lag/lead), so re-running any day, in any order,
  gives the same table.
- **Pure transforms, separate I/O.** Everything in `transforms.py` and
  `quality.py` is DataFrame-in, DataFrame-out, so it's tested locally in seconds.
- **Replay instead of static load.** Airflow run date 2026-10-01 maps to M5
  date 2016-01-01, one day per run (`airflow/dags/common/replay.py`), until 2027-02-19.
- **Subset:** CA stores, FOODS category, top 500 items: real retail data,
  small enough to keep costs near zero.
- **Weather:** M5 store locations are anonymous, so Los Angeles weather is used
  for all CA stores. This is a stated simplification.
- **Spark for a few thousand rows a day is more than this data needs.** The
  jobs are written to scale (partition pruning, no driver-side collection of
  data), and `prepare_m5.py` could move to Spark to process all of M5.

## Roadmap
- **Day 2 (done):** see above.
- **Day 3:** MLOps: weekly retraining DAG for the demand model with **Vertex AI
  Experiments**, champion/challenger promotion, **Vertex AI Model Registry**,
  forecast **drift monitoring** (WAPE over time, alerting); Pub/Sub streaming
  path (BigQuery subscription, dead-letter topic); CDC from Cloud SQL Postgres
  with Datastream.
- **Day 4:** Flask dashboard with live panels and "Ask the inventory agent";
  GitHub Actions CI/CD with the agentic evals as a gate; OpenLineage; Airflow
  on a Compute Engine VM; demo video.

## Cost and cleanup
Serverless Spark bills $0.06 per DCU-hour (standard tier, us-central1) with a
default minimum of 12 DCUs per batch, so a batch running a few minutes costs
a few cents. Each daily run uses two batches: roughly $2-3 for a 30-day
backfill and about the same per month of daily runs. Everything else on
Day 1 (storage, BigQuery) stays within free-tier levels.

Day 2 adds: Cloud Run (scales to zero, so cents unless in use), Gemini calls
(the daily briefing is a handful of calls; an eval run is ~30 calls), and
Artifact Registry storage (a few hundred MB).

Set a budget alert on the project. When you're done: `terraform destroy`.
