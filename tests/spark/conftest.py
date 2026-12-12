"""Shared fixtures for the PySpark unit tests.

These tests run Spark LOCALLY (no GCP, no Dataproc) on tiny hand-made
DataFrames. Needs Java 17+ and `pip install -r requirements-dev.txt`.

    pytest tests/spark -q
"""

import sys
from pathlib import Path

import pytest

# Make `import pipeline_lib` work from the repo's spark/ folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "spark"))


@pytest.fixture(scope="session")
def spark():
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[1]")
        .appName("pipeline-unit-tests")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "1")  # tiny data: avoid 200 empty tasks
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()
