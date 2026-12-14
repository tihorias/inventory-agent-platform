# -----------------------------------------------------------------------------
# streaming.tf  (Day 3)
#
#   POS simulator --> topic sale-events (Avro schema check)
#                       --> BigQuery subscription --> <env>_bronze.sale_events_stream
#                       --> after 5 failed deliveries --> topic sale-events-dlq
#
# A BigQuery subscription writes messages straight into a table: no Dataflow
# job or consumer code to run. Pub/Sub delivers AT LEAST once, so the raw
# table can contain duplicates; gold.live_sales de-duplicates by event_id.
# -----------------------------------------------------------------------------

data "google_project" "this" {}

locals {
  pubsub_agent = "serviceAccount:service-${data.google_project.this.number}@gcp-sa-pubsub.iam.gserviceaccount.com"
  stream_ds    = "${var.streaming_env}_bronze"
}

# Raw stream table: the event fields (from the topic schema) + Pub/Sub metadata.
resource "google_bigquery_table" "sale_events_stream" {
  dataset_id          = google_bigquery_dataset.layer[local.stream_ds].dataset_id
  table_id            = "sale_events_stream"
  deletion_protection = false
  description         = "Raw POS events from Pub/Sub (at-least-once: may contain duplicate event_ids)"

  time_partitioning {
    type  = "DAY"
    field = "publish_time"
  }
  clustering = ["store_id", "item_id"]

  schema = jsonencode([
    { name = "event_id", type = "STRING", mode = "NULLABLE" },
    { name = "event_ts", type = "STRING", mode = "NULLABLE", description = "Event time (store clock), ISO-8601" },
    { name = "store_id", type = "STRING", mode = "NULLABLE" },
    { name = "item_id", type = "STRING", mode = "NULLABLE" },
    { name = "units", type = "INTEGER", mode = "NULLABLE" },
    { name = "unit_price", type = "FLOAT", mode = "NULLABLE" },
    { name = "subscription_name", type = "STRING", mode = "NULLABLE" },
    { name = "message_id", type = "STRING", mode = "NULLABLE" },
    { name = "publish_time", type = "TIMESTAMP", mode = "NULLABLE", description = "When Pub/Sub received it" },
    { name = "attributes", type = "STRING", mode = "NULLABLE" },
  ])
}

# Pub/Sub's own service agent writes the rows, so it needs table access.
resource "google_bigquery_table_iam_member" "pubsub_writes_stream" {
  dataset_id = google_bigquery_table.sale_events_stream.dataset_id
  table_id   = google_bigquery_table.sale_events_stream.table_id
  role       = "roles/bigquery.dataEditor"
  member     = local.pubsub_agent
}

resource "google_pubsub_subscription" "sale_events_bq" {
  name  = "sale-events-to-bigquery"
  topic = google_pubsub_topic.sale_events.id

  bigquery_config {
    table               = "${var.project_id}.${google_bigquery_table.sale_events_stream.dataset_id}.${google_bigquery_table.sale_events_stream.table_id}"
    use_topic_schema    = true # columns map to the Avro fields
    write_metadata      = true # + message_id, publish_time, ...
    drop_unknown_fields = true
  }

  # Messages BigQuery keeps rejecting go to the dead-letter topic instead of
  # blocking the subscription or being lost.
  dead_letter_policy {
    dead_letter_topic     = google_pubsub_topic.sale_events_dlq.id
    max_delivery_attempts = 5
  }
  retry_policy {
    minimum_backoff = "10s"
    maximum_backoff = "300s"
  }

  depends_on = [google_bigquery_table_iam_member.pubsub_writes_stream]
}

# Lets you inspect dead-lettered messages: gcloud pubsub subscriptions pull sale-events-dlq-inspect
resource "google_pubsub_subscription" "sale_events_dlq_inspect" {
  name                       = "sale-events-dlq-inspect"
  topic                      = google_pubsub_topic.sale_events_dlq.id
  message_retention_duration = "604800s"
}

# Dead-lettering needs the Pub/Sub agent to publish to the DLQ and to ack
# the original subscription.
resource "google_pubsub_topic_iam_member" "pubsub_publishes_dlq" {
  topic  = google_pubsub_topic.sale_events_dlq.id
  role   = "roles/pubsub.publisher"
  member = local.pubsub_agent
}

resource "google_pubsub_subscription_iam_member" "pubsub_acks_source" {
  subscription = google_pubsub_subscription.sale_events_bq.id
  role         = "roles/pubsub.subscriber"
  member       = local.pubsub_agent
}

# Live view in GOLD over the raw stream: de-duplicated by event_id and rolled
# up to (day, store, item). It is an AUTHORIZED VIEW (see below), so the MCP
# server and dashboard can read it without any access to bronze.
resource "google_bigquery_table" "live_sales" {
  dataset_id          = google_bigquery_dataset.layer["${var.streaming_env}_gold"].dataset_id
  table_id            = "live_sales"
  deletion_protection = false
  description         = "Today's sales from the POS stream (deduplicated), until the nightly batch lands"

  view {
    use_legacy_sql = false
    query          = <<-SQL
      SELECT
        DATE(SAFE.PARSE_DATETIME('%Y-%m-%dT%H:%M:%S', event_ts)) AS sale_date,
        store_id,
        item_id,
        SUM(units) AS units,
        COUNT(*) AS transactions,
        ROUND(SUM(units * unit_price), 2) AS revenue,
        -- Store clock, not UTC: POS terminals stamp local time. DATETIME has no
        -- time zone, so nobody (person or agent) mistakes it for UTC.
        MAX(SAFE.PARSE_DATETIME('%Y-%m-%dT%H:%M:%S', event_ts)) AS last_sale_local,
        MAX(publish_time) AS last_received_at
      FROM (
        SELECT * FROM `${var.project_id}.${google_bigquery_table.sale_events_stream.dataset_id}.sale_events_stream`
        WHERE publish_time >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY)
        QUALIFY ROW_NUMBER() OVER (PARTITION BY event_id ORDER BY publish_time) = 1
      )
      GROUP BY sale_date, store_id, item_id
    SQL
  }
}

resource "google_bigquery_dataset_access" "live_sales_authorized" {
  dataset_id = google_bigquery_dataset.layer[local.stream_ds].dataset_id
  view {
    project_id = var.project_id
    dataset_id = google_bigquery_table.live_sales.dataset_id
    table_id   = google_bigquery_table.live_sales.table_id
  }
}

# Day 4: per-minute stream health for the dashboard (events received, unique
# events, so duplicates = events - unique). Also an authorized view, so the
# dashboard still needs no access to bronze.
resource "google_bigquery_table" "stream_minutely" {
  dataset_id          = google_bigquery_dataset.layer["${var.streaming_env}_gold"].dataset_id
  table_id            = "stream_minutely"
  deletion_protection = false
  description         = "POS stream health per minute (last 7 days): events received and unique event ids"

  view {
    use_legacy_sql = false
    query          = <<-SQL
      SELECT
        TIMESTAMP_TRUNC(publish_time, MINUTE) AS minute,
        COUNT(*) AS events,
        COUNT(DISTINCT event_id) AS unique_events,
        COUNT(DISTINCT store_id) AS stores
      FROM `${var.project_id}.${google_bigquery_table.sale_events_stream.dataset_id}.sale_events_stream`
      WHERE publish_time >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY)
      GROUP BY minute
    SQL
  }
}

resource "google_bigquery_dataset_access" "stream_minutely_authorized" {
  dataset_id = google_bigquery_dataset.layer[local.stream_ds].dataset_id
  view {
    project_id = var.project_id
    dataset_id = google_bigquery_table.stream_minutely.dataset_id
    table_id   = google_bigquery_table.stream_minutely.table_id
  }
  # Dataset access entries are edited one at a time; don't race live_sales'.
  depends_on = [google_bigquery_dataset_access.live_sales_authorized]
}

# The dashboard reads one Pub/Sub metric: messages waiting in the dead-letter
# subscription (a read-only role, no data access).
resource "google_project_iam_member" "dashboard_monitoring" {
  project = var.project_id
  role    = "roles/monitoring.viewer"
  member  = "serviceAccount:${google_service_account.dashboard.email}"
}

# The simulator as a Cloud Run Job runs as its own account: publish only.
resource "google_service_account" "pos_simulator" {
  account_id   = "pos-simulator"
  display_name = "POS stream simulator"
}

resource "google_pubsub_topic_iam_member" "simulator_publishes" {
  topic  = google_pubsub_topic.sale_events.id
  role   = "roles/pubsub.publisher"
  member = "serviceAccount:${google_service_account.pos_simulator.email}"
}

resource "google_storage_bucket_iam_member" "simulator_reads_source" {
  bucket = google_storage_bucket.lake.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.pos_simulator.email}"
}

# It looks up "today" and current prices in gold: job user + read on gold only.
resource "google_project_iam_member" "simulator_jobuser" {
  project = var.project_id
  role    = "roles/bigquery.jobUser"
  member  = "serviceAccount:${google_service_account.pos_simulator.email}"
}

resource "google_bigquery_dataset_iam_member" "simulator_reads_gold" {
  dataset_id = google_bigquery_dataset.layer["${var.streaming_env}_gold"].dataset_id
  role       = "roles/bigquery.dataViewer"
  member     = "serviceAccount:${google_service_account.pos_simulator.email}"
}
