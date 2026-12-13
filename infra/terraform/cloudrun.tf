# -----------------------------------------------------------------------------
# cloudrun.tf  (Day 2)
# Where the MCP server's container image lives, and who may call the server.
#
# The Cloud Run SERVICE itself is deployed with `make mcp-deploy` (gcloud),
# because a service can't be created before its image exists. Terraform owns
# the long-lived pieces around it: the image registry and the IAM.
# -----------------------------------------------------------------------------

resource "google_artifact_registry_repository" "containers" {
  location      = var.region
  repository_id = "containers"
  format        = "DOCKER"
  description   = "Images for Cloud Run services (MCP server, dashboard)"

  # Keep the registry small: only the 10 most recent images per service.
  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions {
      keep_count = 10
    }
  }
  cleanup_policies {
    id     = "delete-old"
    action = "DELETE"
    condition {
      older_than = "2592000s" # 30 days
    }
  }

  depends_on = [google_project_service.apis]
}

output "container_registry" {
  value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.containers.repository_id}"
}
