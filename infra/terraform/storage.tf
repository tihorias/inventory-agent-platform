# -----------------------------------------------------------------------------
# storage.tf
# Two buckets:
#   1. lake   - the file side of the medallion architecture.
#               source/  : the prepared M5 files we "replay" one day at a time
#               bronze/  : raw files exactly as ingested, partitioned by dt=
#   2. models - versioned ML artifacts (the DQN weights), Day 2.
# -----------------------------------------------------------------------------

resource "google_storage_bucket" "lake" {
  name     = "${var.project_id}-lake"
  location = var.bq_location

  # Uniform access = permissions only through IAM, no per-object ACLs.
  # This is Google's recommended secure default.
  uniform_bucket_level_access = true

  # Portfolio convenience: lets `terraform destroy` delete a non-empty bucket.
  # Never set this on a real production bucket.
  force_destroy = true

  # Cost control: raw files nobody reads after a month move to cheaper storage.
  lifecycle_rule {
    condition {
      age            = 30
      matches_prefix = ["bronze/"]
    }
    action {
      type          = "SetStorageClass"
      storage_class = "NEARLINE"
    }
  }

  depends_on = [google_project_service.apis]
}

resource "google_storage_bucket" "models" {
  name                        = "${var.project_id}-models"
  location                    = var.bq_location
  uniform_bucket_level_access = true
  force_destroy               = true

  # Object versioning keeps every previous model file. If a retrained DQN is
  # bad, rolling back is just restoring the previous object version.
  versioning {
    enabled = true
  }

  depends_on = [google_project_service.apis]
}
