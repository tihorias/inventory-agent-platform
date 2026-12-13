"""Small BigQuery helper shared by the Airflow ML tasks.

Writes follow the same idempotency rule as the Spark pipeline: a day's data
REPLACES that day's partition (`table$YYYYMMDD`, WRITE_TRUNCATE), using the
explicit schema from the table's contract file. Re-running a day can never
create duplicates.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

DEFAULT_CONTRACTS_DIR = Path(
    os.environ.get("CONTRACTS_DIR", Path(__file__).resolve().parents[2] / "spark" / "pipeline_lib" / "contracts")
)


def load_contract(table: str, contracts_dir: Path = DEFAULT_CONTRACTS_DIR) -> list[dict]:
    return json.loads((Path(contracts_dir) / f"{table}.json").read_text())


def conform(df: pd.DataFrame, table: str, contracts_dir: Path = DEFAULT_CONTRACTS_DIR) -> pd.DataFrame:
    """Return df with exactly the contract's columns, in order, with a
    `_created_at` stamp if the contract has one. Raises if a REQUIRED column is
    missing or contains NULLs - the same check Spark's enforce_contract does."""
    schema = load_contract(table, contracts_dir)
    df = df.copy()
    if any(f["name"] == "_created_at" for f in schema):
        df["_created_at"] = pd.Timestamp(datetime.now(timezone.utc))
    missing = [f["name"] for f in schema if f["name"] not in df.columns]
    if missing:
        raise ValueError(f"{table}: missing columns {missing}")
    for f in schema:
        col = f["name"]
        if f["mode"] == "REQUIRED" and df[col].isna().any():
            raise ValueError(f"{table}: NULLs in REQUIRED column {col}")
        if f["type"] == "DATE":
            df[col] = pd.to_datetime(df[col]).dt.date
        elif f["type"] == "INTEGER":
            df[col] = pd.array(df[col], dtype="Int64")
        elif f["type"] == "FLOAT":
            df[col] = pd.to_numeric(df[col]).astype("float64")
        elif f["type"] == "BOOLEAN":
            df[col] = df[col].astype("boolean")
        elif f["type"] == "STRING":
            df[col] = df[col].astype("string")
    return df[[f["name"] for f in schema]]


class Warehouse:
    """Reads and writes for one environment (dev or prod)."""

    def __init__(self, project: str, env: str = "dev", location: str = "US",
                 contracts_dir: Path = DEFAULT_CONTRACTS_DIR):
        from google.cloud import bigquery  # lazy: tests don't need it

        self.bq = bigquery
        self.project, self.env, self.location = project, env, location
        self.contracts_dir = contracts_dir
        self.client = bigquery.Client(project=project, location=location)

    def table(self, layer: str, name: str) -> str:
        return f"`{self.project}.{self.env}_{layer}.{name}`"

    def query(self, sql: str, _fast: bool = False, **params) -> pd.DataFrame:
        """Run a parameterised query. Parameters are typed from Python values,
        never string-formatted into the SQL (no injection, cache-friendly)."""
        bq = self.bq
        qparams = []
        for name, value in params.items():
            if isinstance(value, date):
                qparams.append(bq.ScalarQueryParameter(name, "DATE", value))
            elif isinstance(value, bool):
                qparams.append(bq.ScalarQueryParameter(name, "BOOL", value))
            elif isinstance(value, int):
                qparams.append(bq.ScalarQueryParameter(name, "INT64", value))
            elif isinstance(value, float):
                qparams.append(bq.ScalarQueryParameter(name, "FLOAT64", value))
            else:
                qparams.append(bq.ScalarQueryParameter(name, "STRING", value))
        job = self.client.query(sql, job_config=bq.QueryJobConfig(query_parameters=qparams))
        # _fast=True streams large results with the BigQuery Storage Read API
        # (needs google-cloud-bigquery-storage and bigquery.readsessions.create).
        return job.result().to_dataframe(create_bqstorage_client=_fast)

    def write_partition(self, df: pd.DataFrame, layer: str, table: str, day: date) -> int:
        """Replace one day's partition of `<env>_<layer>.<table>` with df."""
        bq = self.bq
        rows = conform(df, table, self.contracts_dir)
        schema = [bq.SchemaField(f["name"], f["type"], mode=f["mode"])
                  for f in load_contract(table, self.contracts_dir)]
        destination = f"{self.project}.{self.env}_{layer}.{table}${day.strftime('%Y%m%d')}"
        job = self.client.load_table_from_dataframe(
            rows, destination,
            job_config=bq.LoadJobConfig(schema=schema,
                                        write_disposition=bq.WriteDisposition.WRITE_TRUNCATE),
        )
        job.result()
        return len(rows)

    def append(self, df: pd.DataFrame, layer: str, table: str) -> int:
        """Append rows (used for logs like eval results, where every run is new)."""
        bq = self.bq
        rows = conform(df, table, self.contracts_dir)
        schema = [bq.SchemaField(f["name"], f["type"], mode=f["mode"])
                  for f in load_contract(table, self.contracts_dir)]
        job = self.client.load_table_from_dataframe(
            rows, f"{self.project}.{self.env}_{layer}.{table}",
            job_config=bq.LoadJobConfig(schema=schema,
                                        write_disposition=bq.WriteDisposition.WRITE_APPEND),
        )
        job.result()
        return len(rows)
