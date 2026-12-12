# -----------------------------------------------------------------------------
# pubsub.tf
# The streaming path's entry point, created now so Day 3 is only code.
#
#   sale-events     : the POS simulator publishes one message per sale
#   sale-events-dlq : messages that repeatedly fail go here instead of being lost
#
# The topic has an Avro SCHEMA attached: Pub/Sub itself rejects any message
# that doesn't match, so malformed events never reach BigQuery. That's a
# data contract enforced at the front door.
#
# The BigQuery subscription (topic -> bronze table) is added on Day 3, because
# it needs its destination table to exist first.
# -----------------------------------------------------------------------------

resource "google_pubsub_schema" "sale_event" {
  name = "sale-event-v1"
  type = "AVRO"

  definition = jsonencode({
    type      = "record"
    name      = "SaleEvent"
    namespace = "inventory.pos"
    fields = [
      # event_id lets us de-duplicate: Pub/Sub delivers AT LEAST once, so the
      # same event can arrive twice. Silver keeps one row per event_id.
      { name = "event_id", type = "string" },
      # ISO-8601 string. Kept as a string here for simplicity; silver casts it
      # to TIMESTAMP. Processing uses EVENT time, not arrival time.
      { name = "event_ts", type = "string" },
      { name = "store_id", type = "string" },
      { name = "item_id", type = "string" },
      { name = "units", type = "int" },
      { name = "unit_price", type = "double" },
    ]
  })

  depends_on = [google_project_service.apis]
}

resource "google_pubsub_topic" "sale_events" {
  name = "sale-events"

  schema_settings {
    schema   = google_pubsub_schema.sale_event.id
    encoding = "JSON" # messages are JSON text validated against the Avro schema
  }

  # Keep unacknowledged messages for 1 day so a short outage doesn't lose data.
  message_retention_duration = "86400s"
}

resource "google_pubsub_topic" "sale_events_dlq" {
  name = "sale-events-dlq"
}
