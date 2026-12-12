# -----------------------------------------------------------------------------
# outputs.tf
# Values printed after `terraform apply`. The defaults in .env.example already
# match these names; check them if you changed anything.
# -----------------------------------------------------------------------------

output "lake_bucket" {
  value = google_storage_bucket.lake.name
}

output "models_bucket" {
  value = google_storage_bucket.models.name
}

output "airflow_service_account" {
  value = google_service_account.airflow.email
}

output "spark_service_account" {
  value = google_service_account.spark.email
}

output "spark_subnet" {
  description = "Subnet the Serverless Spark batches run in"
  value       = google_compute_subnetwork.spark.id
}

output "mcp_service_account" {
  value = google_service_account.mcp.email
}

output "dashboard_service_account" {
  value = google_service_account.dashboard.email
}

output "datasets" {
  value = sort([for d in google_bigquery_dataset.layer : d.dataset_id])
}
