# -----------------------------------------------------------------------------
# bigquery.tf
# Datasets: one per (environment x layer), e.g. dev_bronze, prod_gold.
#
#   bronze - raw data loaded by Airflow, never modified by hand
#   gold   - star schema the agent and dashboard read (built by Spark)
#   ops    - pipeline metadata: data-quality results, run metrics, agent runs
#
# SILVER lives in the lake (parquet on Cloud Storage, gs://<lake>/silver/),
# the usual lakehouse pattern for Spark pipelines, so it has no dataset here.
#
# Table schemas are explicit, never auto-detected. Gold and ops schemas are
# read from spark/pipeline_lib/contracts/*.json - the SAME files the Spark
# jobs enforce. One source of truth for each table's shape.
# -----------------------------------------------------------------------------

locals {
  layers = ["bronze", "gold", "ops"]

  # Cartesian product -> {"dev_bronze" = {env="dev", layer="bronze"}, ...}
  env_layers = {
    for pair in setproduct(var.environments, local.layers) :
    "${pair[0]}_${pair[1]}" => { env = pair[0], layer = pair[1] }
  }

  contracts_dir = "${path.module}/../../spark/pipeline_lib/contracts"

  # Gold tables built by Spark, and how each one is partitioned.
  # partition_field = null -> small table, replaced whole on every run.
  gold_tables = {
    fct_daily_sales        = { partition_field = "sale_date", clustering = ["store_id", "item_id"] }
    agg_daily_store_sales  = { partition_field = "sale_date", clustering = ["store_id"] }
    dim_date               = { partition_field = null, clustering = null }
    dim_store              = { partition_field = null, clustering = null }
    dim_item               = { partition_field = null, clustering = null }
    dim_item_price_history = { partition_field = null, clustering = ["store_id", "item_id"] }

    # Day 2: written by the inventory_agent_pipeline DAG (forecast + DQN).
    # One partition per business day, replaced on every (re)run.
    demand_forecast         = { partition_field = "as_of_date", clustering = ["store_id", "item_id"] }
    inventory_position      = { partition_field = "as_of_date", clustering = ["store_id", "item_id"] }
    open_orders             = { partition_field = "as_of_date", clustering = ["store_id", "item_id"] }
    reorder_recommendations = { partition_field = "as_of_date", clustering = ["store_id", "action"] }
  }

  # Ops tables written by the agent side of the platform (Day 2).
  ops_tables = {
    forecast_selection = { partition_field = "as_of_date" } # backtest WAPE per series (drift input)
    agent_briefings    = { partition_field = "as_of_date" } # daily LLM briefing + which tools it used
    agent_eval_results = { partition_field = "run_at" }     # agentic eval runs (CI quality gate)

    # Day 3: MLOps, streaming and policy experiments
    model_evaluations     = { partition_field = "evaluated_at" } # champion vs challenger per training run
    forecast_accuracy     = { partition_field = "as_of_date" }   # live accuracy by horizon
    drift_metrics         = { partition_field = "as_of_date" }   # WAPE ratio + PSI, with status
    stream_reconciliation = { partition_field = "m5_date" }      # POS stream vs daily batch
    policy_experiments    = { partition_field = "run_at" }       # offline A/B replays of policy rules

    # Day 4: replay cursor and Airflow run history (for the dashboard)
    replay_log    = { partition_field = "assigned_at" } # which M5 day each daily run processes
    pipeline_runs = { partition_field = "start_time" }  # one row per finished DAG run
    task_runs     = { partition_field = "start_time" }  # one row per finished task
  }
  ops_env_tables = {
    for pair in setproduct(var.environments, keys(local.ops_tables)) :
    "${pair[0]}.${pair[1]}" => merge(local.ops_tables[pair[1]], { env = pair[0], table = pair[1] })
  }

  # (env, table) pairs -> {"dev.fct_daily_sales" = {...}, ...}
  gold_env_tables = {
    for pair in setproduct(var.environments, keys(local.gold_tables)) :
    "${pair[0]}.${pair[1]}" => merge(local.gold_tables[pair[1]], { env = pair[0], table = pair[1] })
  }
}

resource "google_bigquery_dataset" "layer" {
  for_each = local.env_layers

  dataset_id  = each.key # e.g. "dev_bronze"
  location    = var.bq_location
  description = "${each.value.layer} layer for the ${each.value.env} environment"

  labels = {
    env   = each.value.env
    layer = each.value.layer
  }

  # Lets `terraform destroy` remove datasets that still contain tables.
  delete_contents_on_destroy = true

  depends_on = [google_project_service.apis]
}

# =============================================================================
# BRONZE (one copy per environment)
# =============================================================================

# Daily item-store sales, one row per (item, store, day).
# Partitioned by sale_date: each Airflow run overwrites exactly ONE partition,
# which is what makes the load idempotent (re-running a day can't duplicate).
# Clustered by store/item: queries filtering on them scan less = cheaper.
resource "google_bigquery_table" "sales_raw" {
  for_each = toset(var.environments)

  dataset_id          = google_bigquery_dataset.layer["${each.key}_bronze"].dataset_id
  table_id            = "sales_raw"
  deletion_protection = false

  time_partitioning {
    type  = "DAY"
    field = "sale_date"
  }
  clustering = ["store_id", "item_id"]

  schema = jsonencode([
    { name = "id", type = "STRING", mode = "REQUIRED", description = "M5 row id: item_store_evaluation" },
    { name = "item_id", type = "STRING", mode = "REQUIRED" },
    { name = "dept_id", type = "STRING", mode = "NULLABLE" },
    { name = "cat_id", type = "STRING", mode = "NULLABLE" },
    { name = "store_id", type = "STRING", mode = "REQUIRED" },
    { name = "state_id", type = "STRING", mode = "NULLABLE" },
    { name = "d", type = "STRING", mode = "NULLABLE", description = "M5 day index, e.g. d_1800" },
    { name = "sale_date", type = "DATE", mode = "REQUIRED", description = "Business date (M5 calendar)" },
    { name = "units", type = "INTEGER", mode = "NULLABLE" },
    { name = "_ingested_at", type = "TIMESTAMP", mode = "NULLABLE", description = "When Airflow loaded the row" },
    { name = "_source_file", type = "STRING", mode = "NULLABLE", description = "Bronze file the row came from (lineage)" },
  ])
}

# Daily weather for the M5 date, from the Open-Meteo historical archive.
resource "google_bigquery_table" "weather_raw" {
  for_each = toset(var.environments)

  dataset_id          = google_bigquery_dataset.layer["${each.key}_bronze"].dataset_id
  table_id            = "weather_raw"
  deletion_protection = false

  time_partitioning {
    type  = "DAY"
    field = "weather_date"
  }

  schema = jsonencode([
    { name = "weather_date", type = "DATE", mode = "REQUIRED" },
    { name = "location", type = "STRING", mode = "REQUIRED" },
    { name = "temp_max_c", type = "FLOAT", mode = "NULLABLE" },
    { name = "temp_min_c", type = "FLOAT", mode = "NULLABLE" },
    { name = "precipitation_mm", type = "FLOAT", mode = "NULLABLE" },
    { name = "_ingested_at", type = "TIMESTAMP", mode = "NULLABLE" },
    { name = "_source", type = "STRING", mode = "NULLABLE" },
  ])
}

# M5 calendar: static reference data, loaded once by scripts/prepare_m5.py.
resource "google_bigquery_table" "calendar_raw" {
  for_each = toset(var.environments)

  dataset_id          = google_bigquery_dataset.layer["${each.key}_bronze"].dataset_id
  table_id            = "calendar_raw"
  deletion_protection = false

  schema = jsonencode([
    { name = "cal_date", type = "DATE", mode = "REQUIRED" },
    { name = "wm_yr_wk", type = "INTEGER", mode = "REQUIRED", description = "Walmart fiscal week id" },
    { name = "weekday", type = "STRING", mode = "NULLABLE" },
    { name = "wday", type = "INTEGER", mode = "NULLABLE" },
    { name = "month", type = "INTEGER", mode = "NULLABLE" },
    { name = "year", type = "INTEGER", mode = "NULLABLE" },
    { name = "d", type = "STRING", mode = "NULLABLE" },
    { name = "event_name_1", type = "STRING", mode = "NULLABLE" },
    { name = "event_type_1", type = "STRING", mode = "NULLABLE" },
    { name = "event_name_2", type = "STRING", mode = "NULLABLE" },
    { name = "event_type_2", type = "STRING", mode = "NULLABLE" },
    { name = "snap_ca", type = "INTEGER", mode = "NULLABLE", description = "1 if SNAP benefits were paid out in CA that day" },
  ])
}

# Weekly sell prices per item and store, loaded once by scripts/prepare_m5.py.
resource "google_bigquery_table" "sell_prices_raw" {
  for_each = toset(var.environments)

  dataset_id          = google_bigquery_dataset.layer["${each.key}_bronze"].dataset_id
  table_id            = "sell_prices_raw"
  deletion_protection = false
  clustering          = ["store_id", "item_id"]

  schema = jsonencode([
    { name = "store_id", type = "STRING", mode = "REQUIRED" },
    { name = "item_id", type = "STRING", mode = "REQUIRED" },
    { name = "wm_yr_wk", type = "INTEGER", mode = "REQUIRED" },
    { name = "sell_price", type = "FLOAT", mode = "NULLABLE" },
  ])
}

# =============================================================================
# GOLD (schemas come from the shared contract files)
# =============================================================================
resource "google_bigquery_table" "gold" {
  for_each = local.gold_env_tables

  dataset_id          = google_bigquery_dataset.layer["${each.value.env}_gold"].dataset_id
  table_id            = each.value.table
  deletion_protection = false
  clustering          = each.value.clustering

  # Only partitioned tables get a time_partitioning block.
  dynamic "time_partitioning" {
    for_each = each.value.partition_field == null ? [] : [each.value.partition_field]
    content {
      type  = "DAY"
      field = time_partitioning.value
    }
  }

  schema = file("${local.contracts_dir}/${each.value.table}.json")
}

# =============================================================================
# OPS
# =============================================================================

# One row per data-quality check per business date, written by the Spark
# quality-gate job. The dashboard charts the pass rate over time.
resource "google_bigquery_table" "dq_results" {
  for_each = toset(var.environments)

  dataset_id          = google_bigquery_dataset.layer["${each.key}_ops"].dataset_id
  table_id            = "dq_results"
  deletion_protection = false

  time_partitioning {
    type  = "DAY"
    field = "m5_date"
  }

  schema = file("${local.contracts_dir}/dq_results.json")
}

# Agent-side ops tables (Day 2). Same contract-file pattern as gold.
resource "google_bigquery_table" "ops" {
  for_each = local.ops_env_tables

  dataset_id          = google_bigquery_dataset.layer["${each.value.env}_ops"].dataset_id
  table_id            = each.value.table
  deletion_protection = false

  time_partitioning {
    type  = "DAY"
    field = each.value.partition_field
  }

  schema = file("${local.contracts_dir}/${each.value.table}.json")
}
