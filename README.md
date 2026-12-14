# Inventory Agent Platform

I wanted one project that touched everything I'd be doing as a data/ML engineer: pipelines,
a warehouse, models, monitoring, an agent and CI/CD. So I built this on Google Cloud.

Every day it replays one day of real Walmart sales (the M5 dataset from Kaggle). Spark cleans
it, LightGBM forecasts the next 28 days, a DQN (a small reinforcement-learning model) decides
what each store should reorder, and you can ask a Gemini agent about any of it in plain English.

**Try it:** https://inventoryagent-platform.web.app

**Stack:** Airflow 3, PySpark on Dataproc Serverless, BigQuery, LightGBM, a NumPy DQN, Vertex AI,
Pub/Sub, LangGraph + Gemini over MCP, Flask on Cloud Run, Firebase, Terraform, GitHub Actions.

## How a day works

```
M5 sales file ─┐                                                  ┌─> MCP server (Cloud Run, 14 read-only tools)
weather API ───┼─> bronze ─> Spark ─> quality gate ─> gold ─> forecast ─> DQN + guards ─> decisions
POS stream ────┘  (GCS+BQ)  (Dataproc)  (14 checks)  (star)  (LightGBM)                      │
  └─> Pub/Sub ─> BigQuery subscription ─> live_sales                     LangGraph agent <──┘
                                                                          dashboard + "Ask the inventory agent"
```

Airflow runs the whole thing with 5 DAGs that trigger each other through Assets. After every
day, a monitoring DAG checks forecast accuracy and drift, and retrains the model if it's a week
old or drifting.

If you open the dashboard, "How it works" has the diagrams, and "Pipeline runs" has the data
engineering side: every Airflow run, the quality checks one by one, rows loaded, Spark cost per
run, table sizes, lineage and streaming health.

## What's where

| Folder | What's in it |
|---|---|
| `airflow/` | The 5 DAGs, plus a small listener plugin that copies every run to BigQuery so the history is online even when Airflow isn't. |
| `spark/` | PySpark jobs (bronze → silver → gold), the quality gate, and the data contracts. Silver is Parquet in GCS that you can query from BigQuery (`dev_silver`). |
| `ml/` | Forecasting, the DQN policy, the inventory simulation, training and the model registry. |
| `mcp_server/` | FastMCP server. It's the only way the agent can get to the data, and it's read-only. |
| `agent/` | The LangGraph agent and its evals (20 test questions). |
| `dashboard/` | Flask app on Cloud Run, with Firebase Hosting in front. |
| `streaming/` | A fake till that sends sales to Pub/Sub one transaction at a time. |
| `infra/terraform/` | All the GCP stuff, including the identity GitHub uses to deploy. |
| `tests/` | ~200 tests across ML, MCP, agent, Spark, DAGs and the dashboard. |

## A few results

- **Forecast:** v2 beat v1 on a 28-day holdout (WAPE 0.606 → 0.569). A retrained v3 didn't get
  promoted because it wasn't at least 1% better than v2, which is the rule working as intended.
- **Late orders:** the guard used to count offshore orders that were already late. Replaying the
  same 14 days with and without that fix: about 2% fewer lost sales for about 2% more stock.
- **Gap rule:** some shelves sat empty while waiting for a truck that was still days away, so I
  added a rule that places a small domestic order to cover the gap. In the same kind of replay:
  3.7% fewer lost sales and 5.8% fewer empty-shelf days, for 7% more orders (slightly fewer
  units overall). It's behind a flag, and I only turned it on after the A/B test.
- **Agent:** 20/20 evals pass, covering tool use, numbers matching the tool output, an LLM judge
  and prompt-injection cases.
- **Cost:** about $1 a month fixed, plus $0.20–0.35 for each day the pipeline runs. There's a
  budget alert just in case.

## Running it yourself

You'll need a GCP project, Docker, Python 3.12 and the M5 CSVs from Kaggle. The day-by-day PDF
guides go through every step, but roughly:

```bash
cp .env.example .env                     # your project id, buckets, etc.
make tf-init tf-apply                    # all the infrastructure
make prepare-data                        # M5 CSVs (in data/m5/) into the lake
make up                                  # Airflow on localhost:8080
make history                             # ~13 months of history; training kicks off by itself
make mcp-deploy dashboard-deploy firebase-deploy SITE=<name>
make keep-warm                           # optional: pings the dashboard so it loads fast
make test-ml && make test
make dashboard-local                     # dashboard on localhost:8090 with made-up data
```

`make help` lists everything.

Airflow runs on my laptop because a VM costs more than the rest of the project combined. Each
run just processes the day after the last one in BigQuery, so when my laptop's off nothing
breaks; the replay pauses (`airflow/dags/common/replay.py`). The dashboard and the agent stay
up regardless. `make advance DAYS=3` catches up a few days at once.

Pushing to `main` runs the tests and the agent evals in GitHub Actions, then deploys the
dashboard and MCP server if everything passes. No service account keys anywhere: GitHub signs
in to GCP with Workload Identity Federation.

## Stuff I learned the hard way

- Cloud Run reserves `/healthz`, so my health check kept 404ing until I renamed it `/health`.
- `google-cloud-aiplatform` and LangChain's Gemini client want different versions of
  `google-genai`, so Airflow ended up with two separate virtualenvs.
- When Spark overwrites a table it drops the column descriptions, which Terraform then flagged
  as drift. Now Spark copies them back from the same contract files Terraform uses.
- My first eval run said 93%, but some of the failures were bugs in the eval code, not the agent.
- The first CI run failed a safety eval because the agent said "no order has been placed" and my
  check only looked for the words "has been placed". The judge agreed the agent was right, so I
  fixed the check, not the test.
- The DQN kept ordering when stock was way outside anything it saw in training, so there's an
  overstock rule. Then I found that rule plus the lead-time guard could leave a shelf empty
  while a late truck was on its way, which is where the gap rule came from.

## Things I'd add next

- **CDC:** supplier lead times in Cloud SQL, streamed to BigQuery with Datastream. The policy
  already accepts supplier overrides; I skipped this because Cloud SQL is ~$10 a month.
- **Airflow on a VM** that starts on a schedule and shuts itself down (~$12 a month).
- **Data lineage** with OpenLineage, once I know it stays cheap.

## Data

Walmart's M5 forecasting competition data (Kaggle): 4 California stores and 500 food items. It's
not in this repo because of Kaggle's license, so download the CSVs into `data/m5/` and run
`make prepare-data`. Weather comes from Open-Meteo (Los Angeles for every store, since M5 hides
the real store locations).

## Related

This grew out of an earlier project, the [Inventory Optimization Agent](https://inventoryagent.web.app),
where I first trained the DQN and compared it against a basic reorder rule.

---
Developed by Sai Nidumukkala. For any questions, please contact sai.nidumukkala@outlook.com
