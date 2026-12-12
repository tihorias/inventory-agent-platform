# -----------------------------------------------------------------------------
# versions.tf
# Pins the Terraform CLI and the Google provider so every machine (yours, CI,
# a reviewer's) builds exactly the same infrastructure.
# -----------------------------------------------------------------------------
terraform {
  required_version = ">= 1.6"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0, < 8.0"
    }
  }

  # For a team project you would store state remotely so two people can't
  # apply at once, e.g.:
  #   backend "gcs" { bucket = "<project>-tfstate"  prefix = "inventory-platform" }
  # For a solo portfolio project, local state (terraform.tfstate) is fine.
  # It is git-ignored because it can contain sensitive values.
}

provider "google" {
  project = var.project_id
  region  = var.region
}
