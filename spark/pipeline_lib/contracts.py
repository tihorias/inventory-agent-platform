"""Data contracts: the agreed shape of every table we publish.

Each contract lives in contracts/<table>.json (BigQuery schema format) and is
shared with Terraform, which creates the BigQuery table from the same file.

`enforce_contract()` is called on every DataFrame right before it is written.
It fails the job, with a readable message, if the DataFrame has:
    - a missing column, or an unexpected extra column
    - a column with the wrong type
    - a NULL in a column the contract marks REQUIRED

Failing here, before anything is written, is the point: a bug in a
transformation can never silently reach the agent or the dashboard.
"""

from __future__ import annotations

import json
import pkgutil
from functools import lru_cache

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

# BigQuery type name -> Spark type. Only the types our contracts use.
BQ_TO_SPARK = {
    "STRING": T.StringType(),
    "INTEGER": T.LongType(),  # BigQuery INT64 is 64-bit -> Spark long
    "FLOAT": T.DoubleType(),  # BigQuery FLOAT64 -> Spark double
    "BOOLEAN": T.BooleanType(),
    "DATE": T.DateType(),
    "TIMESTAMP": T.TimestampType(),
}


class ContractViolation(Exception):
    """Raised when a DataFrame doesn't match its table contract."""


@lru_cache(maxsize=None)
def load_contract(table: str) -> tuple[dict, ...]:
    """Read contracts/<table>.json.

    pkgutil.get_data works both from the source tree (unit tests) and from
    inside pipeline_lib.zip on Dataproc, so there's one code path for both.
    """
    raw = pkgutil.get_data("pipeline_lib", f"contracts/{table}.json")
    if raw is None:
        raise FileNotFoundError(f"No contract found for table '{table}'")
    return tuple(json.loads(raw))


def spark_schema(table: str) -> T.StructType:
    """Build the Spark schema for a contract. REQUIRED -> nullable=False."""
    return T.StructType(
        [
            T.StructField(f["name"], BQ_TO_SPARK[f["type"]], nullable=(f.get("mode", "NULLABLE") != "REQUIRED"))
            for f in load_contract(table)
        ]
    )


def enforce_contract(spark: SparkSession, df: DataFrame, table: str) -> DataFrame:
    """Validate `df` against its contract and return it with the contract schema.

    The returned DataFrame:
      - has the columns in contract order
      - carries nullable=False on REQUIRED columns, so the parquet files Spark
        writes mark them REQUIRED - matching the BigQuery table exactly
    """
    contract = load_contract(table)
    expected = [f["name"] for f in contract]
    actual = df.columns

    # 1. Column names: nothing missing, nothing extra.
    missing = [c for c in expected if c not in actual]
    extra = [c for c in actual if c not in expected]
    if missing or extra:
        raise ContractViolation(f"{table}: missing columns {missing}, unexpected columns {extra}")

    # 2. Types: compare exactly. We do NOT cast silently; a type mismatch is
    #    a real bug in the transformation and should be fixed there.
    actual_types = dict(df.dtypes)  # column -> simple type string, e.g. "bigint"
    wrong = []
    for field in contract:
        want = BQ_TO_SPARK[field["type"]].simpleString()
        got = actual_types[field["name"]]
        if want != got:
            wrong.append(f"{field['name']}: expected {want}, got {got}")
    if wrong:
        raise ContractViolation(f"{table}: wrong column types -> " + "; ".join(wrong))

    # 3. NULLs in REQUIRED columns: one pass over the data counts them all.
    required = [f["name"] for f in contract if f.get("mode") == "REQUIRED"]
    if required:
        null_counts = df.select(
            [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in required]
        ).first()
        offenders = {c: null_counts[c] for c in required if null_counts[c]}
        if offenders:
            raise ContractViolation(f"{table}: NULLs in REQUIRED columns {offenders}")

    # 4. Re-apply the schema so REQUIRED columns become non-nullable.
    #    Going through the RDD is fine at this data size (thousands of rows).
    return spark.createDataFrame(df.select(expected).rdd, spark_schema(table))
