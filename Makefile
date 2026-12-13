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

# Day 3 settings come from .env (see .env.example).
ALERT_EMAIL       ?=
TF_VARS := -var="project_id=$(GCP_PROJECT_ID)" -var="alert_email=$(ALERT_EMAIL)"

tf-plan: ## Preview infrastructure changes
	$(TF) plan $(TF_VARS)

tf-apply: ## Create/update infrastructure
	$(TF) apply $(TF_VARS)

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
MODELS_BUCKET ?= $(GCP_PROJECT_ID)-models
TRUST_OVERDUE_ORDERS ?= false
MCP_IMAGE   := $(REGISTRY)/$(MCP_SERVICE):$(shell git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M)
PY          := .venv/bin/python
AGENT_PATH  := PYTHONPATH=ml:agent:.

ml-setup: ## Install ML/MCP/agent packages into .venv (once)
	$(PY) -m pip install -r agent/requirements.txt pytest pytest-asyncio

test-ml: ## Unit tests: forecaster, DQN policy, inventory sim, training, MCP tools, agent, evals, streaming
	PYTHONPATH=. $(PY) -m pytest tests/ml tests/mcp tests/agent tests/test_streaming_events.py -q -p no:cacheprovider

mcp-fake: ## Run the MCP server locally with in-memory fake data (http://localhost:8080/mcp)
	$(AGENT_PATH) $(PY) -m mcp_server.server --fake

mcp-local: ## Run the MCP server locally against BigQuery (uses your gcloud login)
	$(AGENT_PATH) $(PY) -m mcp_server.server

mcp-deploy: ## Build the MCP image (amd64), push it, deploy to Cloud Run (private), grant invokers
	docker buildx build --platform linux/amd64 -f mcp_server/Dockerfile -t $(MCP_IMAGE) --push .
	gcloud run deploy $(MCP_SERVICE) --image $(MCP_IMAGE) --region $(GCP_REGION) \
	  --service-account mcp-server@$(GCP_PROJECT_ID).iam.gserviceaccount.com \
	  --no-allow-unauthenticated --memory 1Gi --cpu 1 --min-instances 0 --max-instances 3 \
	  --set-env-vars GCP_PROJECT_ID=$(GCP_PROJECT_ID),PIPELINE_ENV=$(PIPELINE_ENV),BQ_LOCATION=$(BQ_LOCATION),MODELS_BUCKET=$(MODELS_BUCKET),TRUST_OVERDUE_ORDERS=$(TRUST_OVERDUE_ORDERS)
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

# =============================================================================
# Day 3: history, MLOps, streaming
# =============================================================================
SERVING_IMAGE   := $(REGISTRY)/lgbm-serving:latest
SIMULATOR_IMAGE := $(REGISTRY)/pos-simulator:latest
DATE    ?=
MINUTES ?= 10

scripts-setup: ## Install the Day 3 helper-script packages into .venv (once)
	$(PY) -m pip install -r requirements-scripts.txt

history: ## Load ~13 months of history into silver/gold in one Spark batch (DAG history_backfill)
	$(COMPOSE) run --rm airflow-cli "airflow dags unpause history_backfill && airflow dags trigger history_backfill"

serving-image: ## Build + push the Vertex AI serving container used when registering models
	docker buildx build --platform linux/amd64 -t $(SERVING_IMAGE) --push serving/

train: ## Run champion/challenger training now (DAG demand_model_training)
	$(COMPOSE) run --rm airflow-cli "airflow dags unpause demand_model_training && airflow dags trigger demand_model_training"

monitoring-unpause: ## Turn on daily accuracy + drift monitoring (DAG model_monitoring)
	$(COMPOSE) run --rm airflow-cli "airflow dags unpause model_monitoring"

compare-guard: ## A/B replay: trusting vs not trusting overdue orders (last 14 simulated days)
	$(PY) scripts/compare_guard.py --project $(GCP_PROJECT_ID) --env $(PIPELINE_ENV) --write-bq

stream: ## Stream "today" (or DATE=YYYY-MM-DD) to Pub/Sub over MINUTES minutes
	$(PY) -m streaming.pos_simulator --project $(GCP_PROJECT_ID) --env $(PIPELINE_ENV) --minutes $(MINUTES) $(if $(DATE),--date $(DATE),)

stream-job-deploy: ## Package the simulator as a Cloud Run Job (runs as pos-simulator SA)
	docker buildx build --platform linux/amd64 -f streaming/Dockerfile -t $(SIMULATOR_IMAGE) --push .
	gcloud run jobs deploy pos-simulator --image $(SIMULATOR_IMAGE) --region $(GCP_REGION) \
	  --service-account pos-simulator@$(GCP_PROJECT_ID).iam.gserviceaccount.com --task-timeout 3600 \
	  --args=--project,$(GCP_PROJECT_ID),--env,$(PIPELINE_ENV),--minutes,$(MINUTES)

stream-job-run: ## Run the simulator job in the cloud
	gcloud run jobs execute pos-simulator --region $(GCP_REGION)

dlq-peek: ## Show messages that ended up in the dead-letter topic
	gcloud pubsub subscriptions pull sale-events-dlq-inspect --limit 5
