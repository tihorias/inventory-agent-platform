# -----------------------------------------------------------------------------
# silver.tf  (Day 4)
# Silver lives in the lake as Parquet (written by Spark), not in BigQuery.
# These BigLake tables make it queryable with SQL without copying it:
#
#   gs://<lake>/silver/sales/sale_date=YYYY-MM-DD/*.parquet   -> dev_silver.sales
#   gs://<lake>/silver/weather/weather_date=.../*.parquet     -> dev_silver.weather
#   gs://<lake>/silver/calendar/*.parquet                     -> dev_silver.calendar
#   gs://<lake>/silver/prices/*.parquet                       -> dev_silver.prices
#
# BigLake = an external table that reads through a BigQuery *connection*. The
# connection's own service account reads the bucket, so anyone with access to
# the dataset (e.g. the dashboard) can query silver without any rights on the
# bucket itself. Storage stays in GCS: no extra storage cost.
# -----------------------------------------------------------------------------

resource "google_bigquery_connection" "lake" {
  connection_id = "lake"
  location      = var.bq_location
  friendly_name = "Data lake (silver Parquet)"
  cloud_resource {}
  depends_on = [google_project_service.apis]
}

resource "google_storage_bucket_iam_member" "biglake_reads_lake" {
  bucket = google_storage_bucket.lake.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_bigquery_connection.lake.cloud_resource[0].service_account_id}"
}

resource "google_bigquery_dataset" "silver" {
  dataset_id                 = "${var.pipeline_env}_silver"
  location                   = var.bq_location
  description                = "Silver layer: BigLake tables over the Spark Parquet files in the lake (read-only)"
  labels                     = { env = var.pipeline_env, layer = "silver" }
  delete_contents_on_destroy = true
  depends_on                 = [google_project_service.apis]
}

locals {
  # The wildcard points INTO the partition folders, so Spark's _SUCCESS marker
  # at the folder root is never read as data.
  silver_tables = {
    sales    = { uri = "silver/sales/sale_date=*", prefix = "silver/sales/", note = "Clean daily sales, one row per (day, store, item)" }
    weather  = { uri = "silver/weather/weather_date=*", prefix = "silver/weather/", note = "Daily weather with hot/rain flags" }
    calendar = { uri = "silver/calendar/part-*", prefix = null, note = "M5 calendar with events flattened to flags" }
    prices   = { uri = "silver/prices/part-*", prefix = null, note = "Weekly sell prices (out-of-range prices set to NULL)" }
  }
}

resource "google_bigquery_table" "silver" {
  for_each            = local.silver_tables
  dataset_id          = google_bigquery_dataset.silver.dataset_id
  table_id            = each.key
  description         = each.value.note
  deletion_protection = false

  external_data_configuration {
    source_format = "PARQUET"
    autodetect    = true
    connection_id = google_bigquery_connection.lake.name
    source_uris   = ["gs://${google_storage_bucket.lake.name}/${each.value.uri}"]

    dynamic "hive_partitioning_options" {
      for_each = each.value.prefix == null ? [] : [each.value.prefix]
      content {
        mode                     = "AUTO"
        source_uri_prefix        = "gs://${google_storage_bucket.lake.name}/${hive_partitioning_options.value}"
        require_partition_filter = false
      }
    }
  }

  # The connection must be able to read the files before BigQuery can infer
  # the schema from them.
  depends_on = [google_storage_bucket_iam_member.biglake_reads_lake]
}

# The dashboard lists and may query silver (read-only).
resource "google_bigquery_dataset_iam_member" "dashboard_reads_silver" {
  dataset_id = google_bigquery_dataset.silver.dataset_id
  role       = "roles/bigquery.dataViewer"
  member     = "serviceAccount:${google_service_account.dashboard.email}"
}
