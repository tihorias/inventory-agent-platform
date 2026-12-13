# -----------------------------------------------------------------------------
# Shortcuts for every Day 1 step. Run `make help` to list them.
# Values like PROJECT come from .env.
# -----------------------------------------------------------------------------
include .env
export

TF      := terraform -chdir=infra/terraform
COMPOSE := docker compose
SA      := airflow-runner@$(GCP_PROJECT_ID).iam.gserviceaccount.com

# Backfill window: 30 days by default. Each day runs two Spark batches, so
# a 30-day backfill takes a few hours. Override on the command line,
# e.g. make backfill FROM=2026-10-10 TO=2026-12-08 for 60 days.
FROM ?= 2026-11-09
TO   ?= 2026-12-08

.PHONY: help
help: ## List all commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

# --- Infrastructure ----------------------------------------------------------
tf-init: ## terraform init
	$(TF) init

tf-plan: ## Preview infrastructure changes
	$(TF) plan -var="project_id=$(GCP_PROJECT_ID)"

tf-apply: ## Create/update infrastructure
	$(TF) apply -var="project_id=$(GCP_PROJECT_ID)"

sa-key: ## Create a key file for the Airflow service account (keys/airflow-sa.json)
	gcloud iam service-accounts keys create keys/airflow-sa.json --iam-account=$(SA)

# --- Data --------------------------------------------------------------------
prepare-data: ## Upload daily M5 files + load reference tables (dev and prod)
	python scripts/prepare_m5.py --project $(GCP_PROJECT_ID) --env dev
	python scripts/prepare_m5.py --project $(GCP_PROJECT_ID) --env prod --skip-upload

# --- Airflow -----------------------------------------------------------------
up: ## Build the image and start Airflow (UI on http://localhost:8080)
	$(COMPOSE) up -d --build

down: ## Stop Airflow (keeps run history)
	$(COMPOSE) down

logs: ## Follow scheduler logs
	$(COMPOSE) logs -f airflow-scheduler

unpause: ## Unpause the batch DAG
	$(COMPOSE) run --rm airflow-cli "airflow dags unpause daily_batch_pipeline"

backfill: ## Load history: one run per day from FROM to TO, in order
	$(COMPOSE) run --rm airflow-cli "airflow backfill create --dag-id daily_batch_pipeline --from-date $(FROM) --to-date $(TO) --max-active-runs 1"

# --- Quality -----------------------------------------------------------------
test: ## DAG integrity + date mapping tests (inside the Airflow image)
	$(COMPOSE) run --rm airflow-cli "pytest /opt/airflow/tests/test_dag_integrity.py /opt/airflow/tests/test_replay.py -q"

test-spark: ## PySpark unit tests on your laptop (needs Java 17+, requirements-dev.txt)
	pytest tests/spark tests/test_replay.py -q

spark-batches: ## List recent Serverless Spark batches and their state
	gcloud dataproc batches list --region=$(GCP_REGION) --limit=10

spark-logs: ## Show the driver output of a batch: make spark-logs BATCH=<batch-id>
	gcloud dataproc batches wait $(BATCH) --region=$(GCP_REGION)

# =============================================================================
# Day 2: ML, MCP server, agent
# =============================================================================
MCP_SERVICE := inventory-mcp
REGISTRY    := $(GCP_REGION)-docker.pkg.dev/$(GCP_PROJECT_ID)/containers
MCP_IMAGE   := $(REGISTRY)/$(MCP_SERVICE):$(shell git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M)
PY          := .venv/bin/python
AGENT_PATH  := PYTHONPATH=ml:agent:.

ml-setup: ## Install ML/MCP/agent packages into .venv (once)
	$(PY) -m pip install -r agent/requirements.txt pytest pytest-asyncio

test-ml: ## Unit tests: forecaster, DQN policy, inventory sim, MCP tools, agent graph, eval checks
	$(PY) -m pytest tests/ml tests/mcp tests/agent -q -p no:cacheprovider

mcp-fake: ## Run the MCP server locally with in-memory fake data (http://localhost:8080/mcp)
	$(AGENT_PATH) $(PY) -m mcp_server.server --fake

mcp-local: ## Run the MCP server locally against BigQuery (uses your gcloud login)
	$(AGENT_PATH) $(PY) -m mcp_server.server

mcp-deploy: ## Build the MCP image (amd64), push it, deploy to Cloud Run (private), grant invokers
	docker buildx build --platform linux/amd64 -f mcp_server/Dockerfile -t $(MCP_IMAGE) --push .
	gcloud run deploy $(MCP_SERVICE) --image $(MCP_IMAGE) --region $(GCP_REGION) \
	  --service-account mcp-server@$(GCP_PROJECT_ID).iam.gserviceaccount.com \
	  --no-allow-unauthenticated --memory 1Gi --cpu 1 --min-instances 0 --max-instances 3 \
	  --set-env-vars GCP_PROJECT_ID=$(GCP_PROJECT_ID),PIPELINE_ENV=$(PIPELINE_ENV),BQ_LOCATION=$(BQ_LOCATION)
	for sa in airflow-runner dashboard; do \
	  gcloud run services add-iam-policy-binding $(MCP_SERVICE) --region $(GCP_REGION) \
	    --member serviceAccount:$$sa@$(GCP_PROJECT_ID).iam.gserviceaccount.com --role roles/run.invoker --quiet >/dev/null; \
	done
	@echo "MCP_SERVER_URL=$$(gcloud run services describe $(MCP_SERVICE) --region $(GCP_REGION) --format='value(status.url)')/mcp"

mcp-proxy: ## Tunnel the private Cloud Run MCP server to http://localhost:8081/mcp (uses your login)
	gcloud run services proxy $(MCP_SERVICE) --region $(GCP_REGION) --port 8081

# From a laptop the private Cloud Run server is reached through `make mcp-proxy`
# (your personal login can't mint the ID token a direct call needs).
# MCP=fake uses the in-memory world instead.
ask: ## Ask the agent: make ask Q="Should CA_1 reorder FOODS_3_090?" [MCP=fake]
	MCP_SERVER_URL=$(or $(MCP),http://localhost:8081/mcp) $(AGENT_PATH) $(PY) -m inventory_agent.cli --show-tools "$(Q)"

eval: ## Agentic evals vs the fake world (needs Gemini access): make eval [CASES=id1,id2]
	cd agent && MCP_SERVER_URL=fake PYTHONPATH=../ml:..:. ../$(PY) -m evals.run_evals $(if $(CASES),--cases $(CASES),)

eval-live: ## Agentic evals vs real data through the proxy; stores results in BigQuery
	cd agent && MCP_SERVER_URL=http://localhost:8081/mcp PYTHONPATH=../ml:..:. ../$(PY) -m evals.run_evals --write-bq

agent-unpause: ## Unpause the agent DAG (it then runs after every batch day)
	$(COMPOSE) run --rm airflow-cli "airflow dags unpause inventory_agent_pipeline"

agent-run: ## Run the agent DAG now for the latest gold day
	$(COMPOSE) run --rm airflow-cli "airflow dags trigger inventory_agent_pipeline"
