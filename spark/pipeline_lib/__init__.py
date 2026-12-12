"""Shared PySpark code for the Dataproc jobs in spark/jobs/.

Airflow zips this whole package (including contracts/*.json) into
pipeline_lib.zip and uploads it to Cloud Storage. Each Dataproc batch gets
the zip via `python_file_uris`, so jobs can `import pipeline_lib`.

Modules:
    contracts   - load table schemas (contracts/*.json) and enforce them
    transforms  - PURE functions: DataFrames in, DataFrames out (unit-tested)
    quality     - data-quality checks used by the quality-gate job
    storage     - reading BigQuery, writing parquet, loading into BigQuery
"""
