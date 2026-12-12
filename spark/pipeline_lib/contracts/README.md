# Data contracts (single source of truth)

Each JSON file is the schema of one table, in BigQuery's schema format.
The SAME file is used in two places:

1. **Terraform** (`infra/terraform/bigquery.tf`) creates the BigQuery table
   with exactly this schema, via `file(".../contracts/<table>.json")`.
2. **Spark** (`pipeline_lib/contracts.py`) checks every DataFrame against it
   before publishing: same columns, same types, no NULLs in REQUIRED columns.

Changing a table means changing one file, and both the infrastructure and the
pipeline pick it up. A Spark job whose output doesn't match fails BEFORE
anything is written, so downstream consumers (the MCP server, the dashboard)
never see a broken table.

Types use BigQuery's canonical names (INTEGER, FLOAT, BOOLEAN) so Terraform
doesn't show false "changes" on every plan.
