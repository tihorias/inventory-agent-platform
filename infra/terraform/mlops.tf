# -----------------------------------------------------------------------------
# mlops.tf  (Day 3)
# Permissions for retraining/monitoring, and Cloud Monitoring alerting on drift.
#
# model_monitoring writes three custom metrics every day:
#   custom.googleapis.com/inventory/forecast_wape_ratio_7d   live WAPE / holdout WAPE
#   custom.googleapis.com/inventory/psi_units                data drift, demand
#   custom.googleapis.com/inventory/psi_sell_price           data drift, prices
# Alert policies email you when they cross the ALERT thresholds (same values
# the DAG uses to trigger retraining).
# -----------------------------------------------------------------------------

resource "google_project_iam_member" "airflow_mlops" {
  for_each = toset([
    "roles/bigquery.readSessionUser", # fast reads of ~1M training rows (Storage Read API)
    "roles/monitoring.metricWriter",  # drift metrics
  ])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.airflow.email}"
}

locals {
  drift_metrics = {
    forecast_wape_ratio_7d = { threshold = 1.25, label = "Forecast accuracy drift (live WAPE / holdout WAPE)" }
    psi_units              = { threshold = 0.25, label = "Demand distribution drift (PSI of daily units)" }
    psi_sell_price         = { threshold = 0.25, label = "Price distribution drift (PSI of prices)" }
  }
}

resource "google_monitoring_metric_descriptor" "drift" {
  for_each     = local.drift_metrics
  type         = "custom.googleapis.com/inventory/${each.key}"
  display_name = each.value.label
  description  = "Written daily by the model_monitoring DAG"
  metric_kind  = "GAUGE"
  value_type   = "DOUBLE"
  labels {
    key         = "env"
    value_type  = "STRING"
    description = "dev or prod"
  }
  depends_on = [google_project_service.apis]
}

resource "google_monitoring_notification_channel" "email" {
  count        = var.alert_email == "" ? 0 : 1
  display_name = "Inventory platform alerts"
  type         = "email"
  labels       = { email_address = var.alert_email }
}

resource "google_monitoring_alert_policy" "drift" {
  for_each     = local.drift_metrics
  display_name = "Model drift: ${each.key}"
  combiner     = "OR"

  conditions {
    display_name = "${each.key} above ${each.value.threshold}"
    condition_threshold {
      filter          = "metric.type=\"${google_monitoring_metric_descriptor.drift[each.key].type}\" AND resource.type=\"global\""
      comparison      = "COMPARISON_GT"
      threshold_value = each.value.threshold
      duration        = "0s" # one daily point above the line is enough
      aggregations {
        alignment_period   = "3600s"
        per_series_aligner = "ALIGN_MAX"
      }
    }
  }

  notification_channels = google_monitoring_notification_channel.email[*].id
  documentation {
    content   = "Check ops.drift_metrics and the model_monitoring DAG. An ALERT also triggers demand_model_training (3-day cooldown)."
    mime_type = "text/markdown"
  }
}
