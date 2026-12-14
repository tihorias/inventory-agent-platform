# -----------------------------------------------------------------------------
# variables.tf
# Everything that changes between projects lives here, so the rest of the
# Terraform code never hard-codes a project id or region.
# -----------------------------------------------------------------------------

variable "project_id" {
  description = "Your GCP project id (not the project name)."
  type        = string
}

variable "region" {
  description = "Region for Cloud Run, Vertex AI (Gemini), Pub/Sub and the VM. us-central1 has the widest Gemini availability."
  type        = string
  default     = "us-central1"
}

variable "bq_location" {
  description = "BigQuery multi-region. 'US' is cheapest and works with us-central1."
  type        = string
  default     = "US"
}

variable "environments" {
  description = <<-EOT
    One set of BigQuery datasets is created per environment. CI runs the Spark jobs
    against 'dev' first; only a green 'dev' build is promoted to 'prod'.
  EOT
  type        = list(string)
  default     = ["dev", "prod"]
}

# --- Day 3 ---------------------------------------------------------------------
variable "alert_email" {
  description = "Where Cloud Monitoring sends model-drift alerts. Empty = no email channel."
  type        = string
  default     = ""
}

variable "streaming_env" {
  description = "Environment whose bronze dataset receives the live POS stream."
  type        = string
  default     = "dev"
}

variable "github_repo" {
  description = "GitHub repository allowed to deploy through Workload Identity Federation (owner/name)."
  type        = string
  default     = "tihorias/inventory-agent-platform"
}

variable "pipeline_env" {
  description = "Environment the pipelines actually run in (the lake's silver files belong to it)."
  type        = string
  default     = "dev"
}
