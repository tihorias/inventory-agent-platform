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

## Day 3: history, MLOps and streaming

| Piece | Where | What it does |
|---|---|---|
| History load | `airflow/dags/history_backfill.py`, `spark/jobs/history_load.py` | Loads about 13 months of history in **one Spark batch** instead of 400 daily runs. Gold is replaced with one BigQuery transaction (`DELETE` range + `INSERT` from staging), so a rerun never leaves a half-written range. |
| Retraining | `airflow/dags/demand_model_training.py`, `ml/inventory_ml/training.py` | Every Monday, or when drift fires, or after a history load. Trains a challenger, scores challenger and champion on the same last-28-day holdout, and promotes only if WAPE improves by at least 1% and bias stays within ±0.25. |
| Registry | `ml/inventory_ml/registry.py`, `serving/` | Every version goes to GCS **and** the **Vertex AI Model Registry** (aliases `champion` / `challenger`) with a small serving container; metrics and params go to **Vertex AI Experiments**. The pipeline reads the champion pointer, so promoting a model needs no deploy. |
| Monitoring | `airflow/dags/model_monitoring.py` | After each day's decisions: accuracy by horizon, live-vs-holdout WAPE ratio, and PSI drift of units and price. Results go to BigQuery and **Cloud Monitoring** (alert policies, optional email). An ALERT starts retraining, with a 3-day cooldown. |
| Streaming | `streaming/`, `infra/terraform/streaming.tf` | A POS simulator publishes the day's sales as events to **Pub/Sub** (Avro schema). A **BigQuery subscription** writes them with no code to run; bad messages go to a **dead-letter topic**. `gold.live_sales` deduplicates by event id; the batch pipeline reconciles stream vs official totals per store. |
| Guard fix | `ml/inventory_ml/inventory.py`, `scripts/compare_guard.py` | Orders past their expected date are no longer counted as "arriving soon". An A/B replay measures fill rate, lost sales and stock with and without the fix. |
| Agent | `mcp_server/server.py` | Two new tools (13 in total): `get_model_status` and `get_live_sales`; two new eval cases. |

### Day 3 runbook
```bash
make ml-setup scripts-setup && make test-ml
make tf-apply                  # streaming + MLOps tables, metrics and alerts
make serving-image             # container used when registering models in Vertex AI
make down && make up           # rebuild Airflow with the MLOps virtualenv (after the day's run)
make history                   # one Spark batch: 2015-01-01 .. day before gold starts
# history publishes an Asset -> demand_model_training runs by itself
make monitoring-unpause
make stream MINUTES=10         # live POS events -> Pub/Sub -> BigQuery
make compare-guard             # A/B replay of the overdue-order fix
make mcp-deploy && make eval
```

### Day 3 design decisions
- **Backfill history in one Spark job, not 400 DAG runs.** Daily runs are for
  daily data; a range load is one batch, one transaction, one quality check.
- **Champion/challenger on the same holdout, with a bias limit.** A model
  that's more accurate on average but always under-forecasts causes
  stockouts, so bias is a promotion rule, not just a chart.
- **The champion is a pointer, not a deployment.** Batch scoring reads
  `champion.json`; Vertex AI aliases mirror it. Rolling back is moving a pointer.
- **Two virtualenvs in the Airflow image.** `google-cloud-aiplatform` and
  LangChain's Gemini client need different `google-genai` versions; separate
  venvs avoid a dependency fight that pinning can't solve.
- **Training/serving parity is tested.** One feature builder is used for
  training, evaluation and the daily forecast, and a test checks they give
  identical predictions.
- **Streaming doesn't replace batch.** The stream gives "today so far"; the
  official daily file stays the source of truth, and the difference is
  measured every day (`ops.stream_reconciliation`).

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
- **Day 3 (done):** see above.
- **Day 4:** Flask dashboard with live panels and "Ask the inventory agent";
  GitHub Actions CI/CD with the agentic evals as a gate; OpenLineage; Airflow
  on a Compute Engine VM; demo video.

## Future improvements
- **CDC from an operational database.** Supplier lead times and item
  settings would live in Cloud SQL Postgres (where planners edit them) and
  Datastream would replicate changes to BigQuery within minutes. The policy
  is ready for it: `recommend()` and `simulate_day()` already accept
  supplier overrides, and lead time and reliability are DQN inputs (tested).
  Left out to keep the project's running cost near zero (Cloud SQL alone is
  about $10/month).

## Cost and cleanup
Serverless Spark bills $0.06 per DCU-hour (standard tier, us-central1) with a
default minimum of 12 DCUs per batch, so a batch running a few minutes costs
a few cents. Each daily run uses two batches: roughly $2-3 for a 30-day
backfill and about the same per month of daily runs. Everything else on
Day 1 (storage, BigQuery) stays within free-tier levels.

Day 2 adds: Cloud Run (scales to zero, so cents unless in use), Gemini calls
(the daily briefing is a handful of calls; an eval run is ~30 calls), and
Artifact Registry storage (a few hundred MB).

Day 3 adds: one history Spark batch (well under $1, once), weekly training
inside Airflow (no extra cost), three alert conditions ($0.10 each per
month), and Pub/Sub + BigQuery subscription writes (free tier at this
volume). Nothing is deployed to a Vertex AI endpoint and Experiments has no
TensorBoard behind it, so the registry and experiments cost nothing.

**Running cost: about $0.20-0.35 a day (~$6-10 a month)** with Airflow on
your laptop: mostly the two daily Spark batches and Gemini for the daily
briefing. Nothing runs (or costs) on days Airflow is off.

Set a budget alert on the project. When you're done: `terraform destroy`.
