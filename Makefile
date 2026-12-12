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
	$(COMPOSE) run --rm airflow-cli "pytest /opt/airflow/tests -q --ignore=/opt/airflow/tests/spark"

test-spark: ## PySpark unit tests on your laptop (needs Java 17+, requirements-dev.txt)
	pytest tests/spark tests/test_replay.py -q

spark-batches: ## List recent Serverless Spark batches and their state
	gcloud dataproc batches list --region=$(GCP_REGION) --limit=10

spark-logs: ## Show the driver output of a batch: make spark-logs BATCH=<batch-id>
	gcloud dataproc batches wait $(BATCH) --region=$(GCP_REGION)
