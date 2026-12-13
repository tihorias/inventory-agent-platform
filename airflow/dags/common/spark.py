"""Shared helpers for DAGs that run Spark on Dataproc Serverless.

daily_batch_pipeline keeps its own copies (it was written first); new DAGs
use these so the batch definition lives in one place.
"""

from __future__ import annotations

import logging

from common.settings import (
    ENV, LAKE_BUCKET, PROJECT_ID, SPARK_CODE_DIR, SPARK_CODE_PREFIX, SPARK_PROPERTIES,
    SPARK_RUNTIME_VERSION, SPARK_SERVICE_ACCOUNT, SPARK_SUBNET,
)

log = logging.getLogger(__name__)


def batch_config(job_file: str, args: list[str], pipeline: str, properties: dict | None = None) -> dict:
    """Serverless Spark batch request for spark/jobs/<job_file>."""
    code_root = f"gs://{LAKE_BUCKET}/{SPARK_CODE_PREFIX}"
    return {
        "pyspark_batch": {
            "main_python_file_uri": f"{code_root}/jobs/{job_file}",
            "python_file_uris": [f"{code_root}/pipeline_lib.zip"],
            "args": args,
        },
        "runtime_config": {"version": SPARK_RUNTIME_VERSION, "properties": {**SPARK_PROPERTIES, **(properties or {})}},
        "environment_config": {"execution_config": {
            "service_account": SPARK_SERVICE_ACCOUNT, "subnetwork_uri": SPARK_SUBNET}},
        "labels": {"pipeline": pipeline, "env": ENV, "job": job_file.removesuffix(".py").replace("_", "-")},
    }


def upload_spark_code() -> str:
    """Zip spark/pipeline_lib and upload it with spark/jobs/*.py (same as the
    daily DAG's sync_spark_code task)."""
    import io
    import zipfile
    from pathlib import Path

    from google.cloud import storage

    root = Path(SPARK_CODE_DIR)
    bucket = storage.Client(project=PROJECT_ID).bucket(LAKE_BUCKET)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted((root / "pipeline_lib").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                zf.write(path, path.relative_to(root))
    bucket.blob(f"{SPARK_CODE_PREFIX}/pipeline_lib.zip").upload_from_string(
        buffer.getvalue(), content_type="application/zip")
    for job in sorted((root / "jobs").glob("*.py")):
        bucket.blob(f"{SPARK_CODE_PREFIX}/jobs/{job.name}").upload_from_filename(str(job))
    uri = f"gs://{LAKE_BUCKET}/{SPARK_CODE_PREFIX}"
    log.info("Spark code synced to %s", uri)
    return uri
