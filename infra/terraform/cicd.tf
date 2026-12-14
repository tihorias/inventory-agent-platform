# -----------------------------------------------------------------------------
# cicd.tf  (Day 4)
# Lets GitHub Actions deploy without any stored key (Workload Identity
# Federation): GitHub signs a short-lived OIDC token for each workflow run,
# Google checks it came from YOUR repository and swaps it for a token of the
# github-deployer service account.
# -----------------------------------------------------------------------------

resource "google_iam_workload_identity_pool" "github" {
  workload_identity_pool_id = "github"
  display_name              = "GitHub Actions"
  depends_on                = [google_project_service.apis]
}

resource "google_iam_workload_identity_pool_provider" "github" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "github-oidc"
  display_name                       = "GitHub OIDC"

  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
  attribute_mapping = {
    "google.subject"       = "assertion.sub"
    "attribute.repository" = "assertion.repository"
    "attribute.ref"        = "assertion.ref"
  }
  # Only workflows from this one repository can use the pool at all.
  attribute_condition = "assertion.repository == \"${var.github_repo}\""
}

resource "google_service_account" "github_deployer" {
  account_id   = "github-deployer"
  display_name = "GitHub Actions: evals + deploys"
  depends_on   = [google_project_service.apis]
}

# Any workflow run in the repository may act as the deployer.
resource "google_service_account_iam_member" "github_wif" {
  service_account_id = google_service_account.github_deployer.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}/attribute.repository/${var.github_repo}"
}

# What the deployer can do: push images, deploy Cloud Run, call Gemini (evals).
resource "google_project_iam_member" "github_deployer" {
  for_each = toset([
    "roles/artifactregistry.writer",
    "roles/run.admin",          # deploy services + grant run.invoker on the MCP server
    "roles/aiplatform.user",    # live-Gemini agent evals
  ])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.github_deployer.email}"
}

# Deploying a service that runs as mcp-server / dashboard needs "act as" on them.
resource "google_service_account_iam_member" "github_acts_as" {
  for_each           = { mcp = google_service_account.mcp.name, dashboard = google_service_account.dashboard.name }
  service_account_id = each.value
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.github_deployer.email}"
}

output "github_actions" {
  description = "Paste these into GitHub: Settings -> Secrets and variables -> Actions -> Variables"
  value = {
    GCP_PROJECT_ID = var.project_id
    GCP_REGION     = var.region
    WIF_PROVIDER   = google_iam_workload_identity_pool_provider.github.name
    DEPLOYER_SA    = google_service_account.github_deployer.email
  }
}
