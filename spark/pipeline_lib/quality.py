"""Data-quality checks: the pipeline's QUALITY GATE.

Each check returns a CheckResult instead of raising, so the gate job can run
ALL checks, record every result in ops.dq_results (the dashboard shows them),
and only then fail if anything failed. One bad check never hides another.

All checks are pure functions over DataFrames, so they're unit-tested
locally with tiny hand-made DataFrames (tests/spark/test_quality.py).
"""

from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


@dataclass(frozen=True)
class CheckResult:
    check_name: str
    table_name: str
    failed_rows: int
    details: str = ""

    @property
    def passed(self) -> bool:
        return self.failed_rows == 0

    @property
    def status(self) -> str:
        return "PASS" if self.passed else "FAIL"


def partition_not_empty(df: DataFrame, table: str) -> CheckResult:
    """The day's partition must contain rows.

    Catches the most dangerous silent failure in batch pipelines: every task
    "succeeds" but no data actually arrived.
    """
    n = df.count()
    return CheckResult("partition_not_empty", table, 0 if n > 0 else 1, f"{n} rows")


def unique_key(df: DataFrame, table: str, keys: list[str]) -> CheckResult:
    """No key combination may appear twice (catches join fan-out and double loads)."""
    dupes = df.groupBy(*keys).count().where(F.col("count") > 1).count()
    return CheckResult(f"unique_{'_'.join(keys)}", table, dupes, f"{dupes} duplicated keys")


def not_null(df: DataFrame, table: str, columns: list[str]) -> CheckResult:
    """Listed columns must never be NULL."""
    condition = None
    for c in columns:
        condition = F.col(c).isNull() if condition is None else condition | F.col(c).isNull()
    bad = df.where(condition).count()
    return CheckResult(f"not_null_{'_'.join(columns)}", table, bad, f"{bad} rows with NULLs")


def accepted_values(df: DataFrame, table: str, column: str, values: list[str]) -> CheckResult:
    """Column values must come from an allowed list."""
    bad_rows = df.where(~F.col(column).isin(values))
    bad = bad_rows.count()
    sample = [r[column] for r in bad_rows.select(column).distinct().limit(5).collect()] if bad else []
    return CheckResult(f"accepted_values_{column}", table, bad, f"unexpected values: {sample}")


def referential_integrity(
    child: DataFrame, child_col: str, parent: DataFrame, parent_col: str, table: str
) -> CheckResult:
    """Every child key must exist in the parent dimension (no orphan facts)."""
    orphans = child.select(child_col).distinct().join(
        parent.select(F.col(parent_col).alias(child_col)), child_col, "left_anti"
    )
    n = orphans.count()
    return CheckResult(f"fk_{child_col}", table, n, f"{n} keys missing from parent")


def revenue_consistent(fct: DataFrame, table: str = "fct_daily_sales") -> CheckResult:
    """revenue must equal units x sell_price (within a cent of rounding)."""
    bad = fct.where(
        F.col("sell_price").isNotNull() & (F.abs(F.col("revenue") - F.col("units") * F.col("sell_price")) > 0.01)
    ).count()
    return CheckResult("revenue_consistent", table, bad, f"{bad} rows where revenue != units x price")


def weather_present(fct: DataFrame, table: str = "fct_daily_sales") -> CheckResult:
    """The external weather source delivered data for the day.

    Without this, a silently failing weather API would leave NULLs and the
    agent would reason "no heatwave" when the truth is "no data".
    """
    missing = fct.where(F.col("temp_max_c").isNull()).count()
    return CheckResult("weather_present", table, missing, f"{missing} rows without weather")


def scd2_one_current_version(history: DataFrame, table: str = "dim_item_price_history") -> CheckResult:
    """SCD2 sanity: each (store, item) has exactly ONE current price version."""
    bad = (
        history.groupBy("store_id", "item_id")
        .agg(F.sum(F.col("is_current").cast("int")).alias("current_versions"))
        .where(F.col("current_versions") != 1)
        .count()
    )
    return CheckResult("scd2_one_current_version", table, bad, f"{bad} keys without exactly one current row")
