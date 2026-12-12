# -----------------------------------------------------------------------------
# network.tf
# Serverless Spark runs on VMs with INTERNAL IPs only, inside a VPC subnet
# that you provide. Requirements (from Google's docs):
#   - Private Google Access ON, so the VMs can reach BigQuery and Cloud
#     Storage without public IPs
#   - VMs in the subnet must be able to talk to each other on all ports
#     (Spark driver <-> executors)
#
# A dedicated network keeps the pipeline isolated from anything else in the
# project, and works even in projects whose "default" network was deleted.
# No Cloud NAT is needed: the jobs only talk to Google APIs.
# -----------------------------------------------------------------------------

resource "google_compute_network" "data" {
  name                    = "data-platform-vpc"
  auto_create_subnetworks = false
  depends_on              = [google_project_service.apis]
}

resource "google_compute_subnetwork" "spark" {
  name                     = "spark-subnet"
  region                   = var.region
  network                  = google_compute_network.data.id
  ip_cidr_range            = "10.20.0.0/24" # 256 addresses: plenty for a few small batches
  private_ip_google_access = true
}

# Internal traffic between Spark VMs in this subnet, all ports.
resource "google_compute_firewall" "spark_internal" {
  name          = "spark-allow-internal"
  network       = google_compute_network.data.id
  direction     = "INGRESS"
  source_ranges = [google_compute_subnetwork.spark.ip_cidr_range]

  allow { protocol = "tcp" }
  allow { protocol = "udp" }
  allow { protocol = "icmp" }
}
