# -----------------------------------------------------------------------------
# Shortcuts for every Day 1 step. Run `make help` to list them.
# Values like PROJECT come from .env.
# -----------------------------------------------------------------------------
include .env
export

TF      := terraform -chdir=infra/terraform
COMPOSE := docker compose
SA      := airflow-runner@$(GCP_PROJECT_ID).iam.gserviceaccount.com

# How many days `make advance` processes.
DAYS ?= 1

.PHONY: help
help: ## List all commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

# --- Infrastructure ----------------------------------------------------------
tf-init: ## terraform init
	$(TF) init

# Day 3 settings come from .env (see .env.example).
ALERT_EMAIL       ?=
GITHUB_REPO       ?= tihorias/inventory-agent-platform
TF_VARS := -var="project_id=$(GCP_PROJECT_ID)" -var="alert_email=$(ALERT_EMAIL)" -var="github_repo=$(GITHUB_REPO)"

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

runs-import: ## Copy all past DAG runs into BigQuery for the dashboard's Pipeline runs page (once)
	$(COMPOSE) run --rm airflow-cli "python /opt/airflow/plugins/run_history.py --import-all"

advance: ## Process the next DAYS replay days now (default 1), one run after another
	$(COMPOSE) run --rm airflow-cli "for i in \$$(seq $(DAYS)); do airflow dags trigger daily_batch_pipeline; sleep 2; done"

# --- Quality -----------------------------------------------------------------
test: ## DAG integrity + date mapping tests (inside the Airflow image)
	$(COMPOSE) run --rm airflow-cli "pytest /opt/airflow/tests/test_dag_integrity.py /opt/airflow/tests/test_replay.py /opt/airflow/tests/test_run_history.py -q"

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
DASH_SERVICE := inventory-dashboard
REGISTRY    := $(GCP_REGION)-docker.pkg.dev/$(GCP_PROJECT_ID)/containers
MODELS_BUCKET ?= $(GCP_PROJECT_ID)-models
TRUST_OVERDUE_ORDERS ?= false
GAP_RULE ?= false
MCP_IMAGE   := $(REGISTRY)/$(MCP_SERVICE):$(shell git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M)
DASH_IMAGE  := $(REGISTRY)/$(DASH_SERVICE):$(shell git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M)
PY          := .venv/bin/python
AGENT_PATH  := PYTHONPATH=ml:agent:.

ml-setup: ## Install ML/MCP/agent packages into .venv (once)
	$(PY) -m pip install -r agent/requirements.txt -r dashboard/requirements.txt pytest pytest-asyncio

test-ml: ## Unit tests: forecaster, DQN, inventory sim, training, MCP tools, agent, evals, streaming, dashboard
	PYTHONPATH=.:agent $(PY) -m pytest tests/ml tests/mcp tests/agent tests/test_streaming_events.py tests/dashboard -q -p no:cacheprovider

mcp-fake: ## Run the MCP server locally with in-memory fake data (http://localhost:8080/mcp)
	$(AGENT_PATH) $(PY) -m mcp_server.server --fake

mcp-local: ## Run the MCP server locally against BigQuery (uses your gcloud login)
	$(AGENT_PATH) $(PY) -m mcp_server.server

mcp-deploy: ## Build the MCP image (amd64), push it, deploy to Cloud Run (private), grant invokers
	docker buildx build --platform linux/amd64 -f mcp_server/Dockerfile -t $(MCP_IMAGE) --push .
	gcloud run deploy $(MCP_SERVICE) --image $(MCP_IMAGE) --region $(GCP_REGION) \
	  --service-account mcp-server@$(GCP_PROJECT_ID).iam.gserviceaccount.com \
	  --no-allow-unauthenticated --memory 1Gi --cpu 1 --min-instances 0 --max-instances 3 \
	  --set-env-vars GCP_PROJECT_ID=$(GCP_PROJECT_ID),PIPELINE_ENV=$(PIPELINE_ENV),BQ_LOCATION=$(BQ_LOCATION),MODELS_BUCKET=$(MODELS_BUCKET),TRUST_OVERDUE_ORDERS=$(TRUST_OVERDUE_ORDERS),GAP_RULE=$(GAP_RULE)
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

compare-guard: ## A/B replay of the guard rules: trust/distrust late orders, + gap rule (last 14 simulated days)
	$(PY) scripts/compare_guard.py --project $(GCP_PROJECT_ID) --env $(PIPELINE_ENV) --write-bq

empty-shelf-check: ## Last 14 days: empty shelves with nothing ordered, and which rule decided it
	sed -e 's/$${GCP_PROJECT_ID}/$(GCP_PROJECT_ID)/g' -e 's/$${PIPELINE_ENV}/$(PIPELINE_ENV)/g' scripts/sql/empty_shelf_check.sql \
	  | bq query --project_id=$(GCP_PROJECT_ID) --location=$(BQ_LOCATION) --use_legacy_sql=false --format=pretty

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
	gcloud pubsub subscriptions pull sale-events-dlq-inspect --limit 5   # no --auto-ack: messages stay for later inspection

# =============================================================================
# Day 4: dashboard, Firebase Hosting, run history
# =============================================================================
SITE ?=

dashboard-local: ## Dashboard on http://localhost:8090 with made-up data (DATA=bigquery for your real tables)
	cd dashboard && DASHBOARD_DATA=$(or $(DATA),fake) MCP_SERVER_URL=$(or $(MCP),fake) PORT=8090 \
	  PYTHONPATH=.:../agent ../$(PY) app.py

dashboard-deploy: ## Build + push the dashboard image, deploy it to Cloud Run (public, read-only)
	docker buildx build --platform linux/amd64 -f dashboard/Dockerfile -t $(DASH_IMAGE) --push .
	gcloud run deploy $(DASH_SERVICE) --image $(DASH_IMAGE) --region $(GCP_REGION) \
	  --service-account dashboard@$(GCP_PROJECT_ID).iam.gserviceaccount.com \
	  --allow-unauthenticated --cpu-boost --memory 1Gi --cpu 1 --min-instances 0 --max-instances 2 --concurrency 20 --timeout 120 \
	  --set-env-vars GCP_PROJECT_ID=$(GCP_PROJECT_ID),PIPELINE_ENV=$(PIPELINE_ENV),BQ_LOCATION=$(BQ_LOCATION),DEMO_VIDEO_URL=$(DEMO_VIDEO_URL),MCP_SERVER_URL=$$(gcloud run services describe $(MCP_SERVICE) --region $(GCP_REGION) --format='value(status.url)')/mcp
	@echo "Dashboard: $$(gcloud run services describe $(DASH_SERVICE) --region $(GCP_REGION) --format='value(status.url)')"

keep-warm: ## Ping the dashboard every 10 min, 8 a.m.-midnight Toronto: no cold start or slow first load (~free)
	gcloud services enable cloudscheduler.googleapis.com
	url=$$(gcloud run services describe $(DASH_SERVICE) --region $(GCP_REGION) --format='value(status.url)'); \
	if gcloud scheduler jobs describe dashboard-keep-warm --location $(GCP_REGION) >/dev/null 2>&1; then verb=update; else verb=create; fi; \
	gcloud scheduler jobs $$verb http dashboard-keep-warm --location $(GCP_REGION) \
	  --schedule "*/10 8-23 * * *" --time-zone "America/Toronto" \
	  --uri "$$url/api/warm" --http-method GET --attempt-deadline 180s

keep-warm-off: ## Stop the keep-warm pings
	gcloud scheduler jobs delete dashboard-keep-warm --location $(GCP_REGION) --quiet

firebase-deploy: ## Put Firebase Hosting in front of the dashboard (SITE=my-name for my-name.web.app)
	cd dashboard/firebase && printf '{\n  "projects": {\n    "default": "%s"\n  }\n}\n' "$(GCP_PROJECT_ID)" > .firebaserc && \
	python3 -c "import json,sys; c=json.load(open('firebase.json')); r=c['hosting']['rewrites'][0]['run']; r['serviceId']='$(DASH_SERVICE)'; r['region']='$(GCP_REGION)'; c['hosting'].pop('site',None); c['hosting'].update({'site':'$(SITE)'} if '$(SITE)' else {}); json.dump(c,open('firebase.json','w'),indent=2)" && \
	(npx -y firebase-tools@latest projects:addfirebase $(GCP_PROJECT_ID) >/dev/null 2>&1 || true) && \
	$(if $(SITE),(npx -y firebase-tools@latest hosting:sites:get $(SITE) --project $(GCP_PROJECT_ID) >/dev/null 2>&1 || npx -y firebase-tools@latest hosting:sites:create $(SITE) --project $(GCP_PROJECT_ID)) &&,) \
	npx -y firebase-tools@latest deploy --only hosting --project $(GCP_PROJECT_ID)
	@echo "Live at https://$(or $(SITE),$(GCP_PROJECT_ID)).web.app"

BUDGET ?= 15
budget: ## Email alerts at 50/90/100% of a monthly budget (BILLING=your billing account id, BUDGET=15)
	@test -n "$(BILLING)" || (echo "Set BILLING=XXXXXX-XXXXXX-XXXXXX (gcloud billing accounts list)"; exit 1)
	@# The amount must be in the billing account's own currency (CAD for a Canadian account),
	@# otherwise the API answers INVALID_ARGUMENT. Read it from the account.
	cur=$$(gcloud billing accounts describe $(BILLING) --format='value(currencyCode)'); \
	gcloud billing budgets create --billing-account=$(BILLING) --display-name="inventory-agent-platform" \
	  --budget-amount=$(BUDGET)$${cur:-USD} --filter-projects=projects/$(GCP_PROJECT_ID) \
	  --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0
