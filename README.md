# Inventory Agent Platform

Airflow-orchestrated retail data pipelines, with PySpark on Dataproc Serverless
for transformations, feeding a LangGraph AI agent through MCP. Deployed
end-to-end on Google Cloud with a live Flask dashboard.

> **Status:** Day 1 of 4 complete: infrastructure, batch pipeline and warehouse.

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
  → Pub/Sub (Day 3)   LangGraph agent ──MCP──► MCP server (Cloud Run)
                           │                     tools: query_sales, get_stock_risk,
                           ▼                            get_pipeline_freshness, recommend_reorder (DQN)
                 insights + reorder suggestions ──► Flask dashboard ("Ask the inventory agent")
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
- **Day 2:** FastMCP server on Cloud Run; DQN `recommend_reorder` tool;
  **LangGraph** agent (fixed graph for daily runs, ReAct agent for chat) via
  `langchain-mcp-adapters` and Gemini on Vertex AI; Asset-triggered agent DAG;
  weekly DQN retraining DAG that only promotes a model if it does better.
- **Day 3:** Pub/Sub streaming path (BigQuery subscription, dead-letter topic,
  micro-batch dedupe); CDC from Cloud SQL Postgres with Datastream;
  pipeline metrics and alerting.
- **Day 4:** Flask dashboard with live panels and "Ask the inventory agent";
  OpenLineage (the Dataproc operator can pass lineage info to Spark);
  **agentic evals** (golden-set trajectory and answer evals as a CI gate,
  plus weekly scoring of reorder suggestions against real sales);
  GitHub Actions CI/CD; Airflow on a Compute Engine VM; demo video.

## Cost and cleanup
Serverless Spark bills $0.06 per DCU-hour (standard tier, us-central1) with a
default minimum of 12 DCUs per batch, so a batch running a few minutes costs
a few cents. Each daily run uses two batches: roughly $2-3 for a 30-day
backfill and about the same per month of daily runs. Everything else on
Day 1 (storage, BigQuery) stays within free-tier levels.

Set a budget alert on the project. When you're done: `terraform destroy`.
