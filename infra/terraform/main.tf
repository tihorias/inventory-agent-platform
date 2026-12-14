# -----------------------------------------------------------------------------
# main.tf
# Turns on every Google API the whole 4-day build needs. Enabling them all on
# Day 1 avoids "API not enabled" surprises later (some take minutes to spread).
# -----------------------------------------------------------------------------

locals {
  required_apis = [
    "iam.googleapis.com",                  # service accounts
    "iamcredentials.googleapis.com",       # Day 4: GitHub Actions (Workload Identity Federation)
    "sts.googleapis.com",                  # Day 4: token exchange for WIF
    "billingbudgets.googleapis.com",       # Day 4: budget alert (make budget)
    "cloudresourcemanager.googleapis.com", # project-level IAM bindings
    "storage.googleapis.com",              # data lake + model bucket
    "bigquery.googleapis.com",             # warehouse
    "bigqueryconnection.googleapis.com",   # Day 4: BigLake connection for silver
    "bigquerystorage.googleapis.com",      # fast reads from Spark (Storage Read API)
    "dataproc.googleapis.com",             # Serverless Spark batches
    "pubsub.googleapis.com",               # Day 3 streaming path
    "run.googleapis.com",                  # MCP server, dashboard, simulator
    "artifactregistry.googleapis.com",     # container images for Cloud Run
    "cloudbuild.googleapis.com",           # builds images from source
    "aiplatform.googleapis.com",           # Gemini on Vertex AI
    "compute.googleapis.com",              # VPC + subnet for Dataproc Serverless
    "sqladmin.googleapis.com",             # future: Cloud SQL source for CDC (no cost while unused)
    "datastream.googleapis.com",           # future: CDC replication (no cost while unused)
    "secretmanager.googleapis.com",        # API secrets (none needed so far)
    "monitoring.googleapis.com",           # drift metrics + alert policies (Day 3)
  ]
}

resource "google_project_service" "apis" {
  for_each = toset(local.required_apis)

  service = each.value

  # Never switch an API off on `terraform destroy`: other things in the
  # project might depend on it, and re-enabling can take a while.
  disable_on_destroy = false
}
