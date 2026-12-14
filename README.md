# Inventory Agent Platform

A data platform I built on Google Cloud to practice data and ML engineering end to end.
Every day it replays one day of real Walmart sales (the Kaggle M5 dataset), cleans
it with Spark, forecasts demand, lets a trained reinforcement-learning agent (a DQN)
decide what each store should reorder, and lets you ask an AI agent about any of it.

**Live dashboard:** `https://<your-site>.web.app` · **Stack:** Airflow 3, PySpark on
Dataproc Serverless, BigQuery, LightGBM, a NumPy DQN, Vertex AI, Pub/Sub,
LangGraph + Gemini over MCP, Flask on Cloud Run, Terraform, GitHub Actions.

## How a day flows

```
M5 sales file ─┐                                                  ┌─> MCP server (Cloud Run, 14 read-only tools)
weather API ───┼─> bronze ─> Spark ─> quality gate ─> gold ─> forecast ─> DQN + guards ─> decisions
POS stream ────┘  (GCS+BQ)  (Dataproc)  (14 checks)  (star)  (LightGBM)                      │
  └─> Pub/Sub ─> BigQuery subscription ─> live_sales                     LangGraph agent <──┘
                                                                          dashboard + "Ask the inventory agent"
Airflow runs all of it (5 DAGs, triggered by Assets). Monitoring checks accuracy + drift
after every day and retrains the forecast model when it's stale or drifting.
```

The "How it works" page on the dashboard has the full picture (flowchart, a detailed
GCP view and the data model).
The "Pipeline runs" page shows the data engineering side: every Airflow run, the quality
gate check by check, rows loaded, estimated Spark cost, table sizes and partitions,
lineage, and streaming health.

## What's in here

| Folder | What it is |
|---|---|
| `airflow/` | 5 DAGs: daily batch, forecast + DQN + briefing, monitoring, retraining, history load. Plus a listener plugin that copies run history to BigQuery. |
| `spark/` | PySpark jobs (bronze → silver → gold, quality gate, history load) and the data contracts. Silver is Parquet in the lake, queryable as BigLake tables (`dev_silver`). |
| `ml/` | Forecasting, the DQN policy, the inventory simulation, training and the model registry. |
| `mcp_server/` | FastMCP server: the agent's only way to the data. |
| `agent/` | LangGraph agent and the eval suite (20 cases). |
| `dashboard/` | Flask dashboard (Cloud Run behind Firebase Hosting). |
| `streaming/` | POS simulator that publishes sales to Pub/Sub. |
| `infra/terraform/` | Everything in GCP, including the GitHub deploy identity. |
| `tests/` | ~200 tests: ML, MCP, agent, Spark, DAGs, dashboard. |

## Some numbers

- Forecast model: v2 beat v1 on a 28-day holdout (WAPE 0.606 → 0.569, bias +0.8%); a retrained
  v3 wasn't promoted because it didn't beat v2 by 1%.
- Guard fix: replaying 14 days both ways, not trusting late offshore orders cut lost sales
  1.4% for about 2% more stock.
- Agent evals: 20/20 passing (tool use, numbers grounded in tool output, LLM judge,
  prompt-injection cases).
- Cost: about $1/month fixed plus $0.20–0.35 per day the pipeline runs.

## Running it

You need a GCP project, Docker, Python 3.12 and the M5 data from Kaggle. The day-by-day
PDF guides have every step; the short version:

```bash
cp .env.example .env                     # project id, buckets, etc.
make tf-init tf-apply                    # all the infrastructure
make prepare-data                        # M5 CSVs (from Kaggle, in data/m5/) into the lake
make up                                  # Airflow on localhost:8080 (Docker)
make history                             # load ~13 months of history (then training starts by itself)
make mcp-deploy dashboard-deploy firebase-deploy SITE=<name>
make test-ml && make test                # tests
make dashboard-local                     # dashboard on localhost:8090 with made-up data
```

Airflow runs on my laptop to keep costs down. Each daily run takes the day after the
last one in gold, so days when the laptop is off don't leave gaps
(`airflow/dags/common/replay.py`). The dashboard, the agent and the data stay online
either way. `make advance DAYS=3` processes a few days at once.

`make help` lists every command.

## Things I learned the hard way

- Cloud Run reserves `/healthz`, so my health check 404'd until I renamed it `/health`.
- `google-cloud-aiplatform` and LangChain's Gemini client want different `google-genai`
  versions, so Airflow has two separate virtualenvs.
- Spark replacing a table drops its column descriptions, which showed up as Terraform drift.
  Now they're copied back from the same contract files Terraform uses.
- My first eval run said 93%, but some failures were bugs in the eval harness, not the agent.
- The DQN kept ordering when stock was way outside what it saw in training, so there's an
  overstock rule; late offshore orders caused stockouts, so the guard stops trusting them.

## Future improvements

- **CDC:** keep supplier lead times in Cloud SQL Postgres and stream changes to BigQuery
  with Datastream (the policy already accepts supplier overrides). Skipped because Cloud SQL
  is ~$10/month.
- **Airflow on a VM** that starts on a schedule and shuts itself down (~$12/month total).
- **Data lineage** with OpenLineage, once I'm sure it stays cheap.

## Data

Walmart M5 forecasting competition data (Kaggle): 4 California stores, 500 food items.
The data isn't in this repo (Kaggle's license): download the CSVs into `data/m5/`, then
`make prepare-data` puts them in the lake.
Weather is from Open-Meteo (Los Angeles for all stores, since M5 store locations are hidden).

---
Developed by Sai Nidumukkala. For any questions, please contact sai.nidumukkala@outlook.com
