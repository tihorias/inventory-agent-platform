# -----------------------------------------------------------------------------
# iam.tf
# One service account per component, each with ONLY the permissions it needs
# ("least privilege"). Good interview talking point: the AI agent can read
# gold tables but physically cannot modify or delete anything.
#
#   airflow-runner : loads bronze, submits Spark batches
#   spark-runner   : what the Spark jobs run as (bronze -> silver -> gold)
#   mcp-server     : read-only on gold/ops (Day 2)
#   dashboard      : read-only on gold/ops + calls Gemini (Day 4)
# -----------------------------------------------------------------------------

# =============================================================================
# Airflow
# =============================================================================
resource "google_service_account" "airflow" {
  account_id   = "airflow-runner"
  display_name = "Airflow pipeline runner"
  depends_on   = [google_project_service.apis]
}

locals {
  airflow_project_roles = [
    "roles/bigquery.dataEditor", # load bronze partitions
    "roles/bigquery.jobUser",    # run load jobs
    "roles/dataproc.editor",     # submit and monitor Serverless Spark batches
    "roles/aiplatform.user",     # the agent DAG calls Gemini (Day 2)
    "roles/pubsub.editor",       # streaming path (Day 3)
  ]
}

resource "google_project_iam_member" "airflow" {
  for_each = toset(local.airflow_project_roles)
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.airflow.email}"
}

# Bucket-level storage rights: Airflow can only touch these two buckets.
resource "google_storage_bucket_iam_member" "airflow_lake" {
  bucket = google_storage_bucket.lake.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.airflow.email}"
}

resource "google_storage_bucket_iam_member" "airflow_models" {
  bucket = google_storage_bucket.models.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.airflow.email}"
}

# Airflow submits batches that RUN AS spark-runner. Google requires the
# submitter to have "act as" permission on that service account; this grants
# it for spark-runner only, not for every account in the project.
resource "google_service_account_iam_member" "airflow_acts_as_spark" {
  service_account_id = google_service_account.spark.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.airflow.email}"
}

# =============================================================================
# Spark (Dataproc Serverless batches)
# =============================================================================
resource "google_service_account" "spark" {
  account_id   = "spark-runner"
  display_name = "Serverless Spark job runner"
  depends_on   = [google_project_service.apis]
}

locals {
  spark_project_roles = [
    "roles/dataproc.worker",          # required for Serverless Spark workloads
    "roles/bigquery.dataEditor",      # replace gold partitions, write ops results
    "roles/bigquery.jobUser",         # run load jobs
    "roles/bigquery.readSessionUser", # fast parallel reads (Storage Read API)
  ]
}

resource "google_project_iam_member" "spark" {
  for_each = toset(local.spark_project_roles)
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.spark.email}"
}

resource "google_storage_bucket_iam_member" "spark_lake" {
  bucket = google_storage_bucket.lake.name
  role   = "roles/storage.objectAdmin" # read code/bronze, write silver/gold parquet
  member = "serviceAccount:${google_service_account.spark.email}"
}

# =============================================================================
# MCP server: READ-ONLY on gold and ops, nothing else
# =============================================================================
resource "google_service_account" "mcp" {
  account_id   = "mcp-server"
  display_name = "MCP tool server (read-only)"
  depends_on   = [google_project_service.apis]
}

resource "google_project_iam_member" "mcp_jobuser" {
  project = var.project_id
  role    = "roles/bigquery.jobUser" # needed to run SELECT queries
  member  = "serviceAccount:${google_service_account.mcp.email}"
}

# Dataset-level viewer on gold and ops only. It cannot even SEE bronze.
resource "google_bigquery_dataset_iam_member" "mcp_read" {
  for_each = toset(flatten([
    for env in var.environments : ["${env}_gold", "${env}_ops"]
  ]))
  dataset_id = google_bigquery_dataset.layer[each.value].dataset_id
  role       = "roles/bigquery.dataViewer"
  member     = "serviceAccount:${google_service_account.mcp.email}"
}

resource "google_storage_bucket_iam_member" "mcp_models" {
  bucket = google_storage_bucket.models.name
  role   = "roles/storage.objectViewer" # loads the DQN weights
  member = "serviceAccount:${google_service_account.mcp.email}"
}

# =============================================================================
# Dashboard: reads gold/ops, runs the chat agent (calls Gemini)
# =============================================================================
resource "google_service_account" "dashboard" {
  account_id   = "dashboard"
  display_name = "Flask dashboard"
  depends_on   = [google_project_service.apis]
}

resource "google_project_iam_member" "dashboard" {
  for_each = toset(["roles/bigquery.jobUser", "roles/aiplatform.user"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.dashboard.email}"
}

resource "google_bigquery_dataset_iam_member" "dashboard_read" {
  for_each = toset(flatten([
    for env in var.environments : ["${env}_gold", "${env}_ops"]
  ]))
  dataset_id = google_bigquery_dataset.layer[each.value].dataset_id
  role       = "roles/bigquery.dataViewer"
  member     = "serviceAccount:${google_service_account.dashboard.email}"
}
