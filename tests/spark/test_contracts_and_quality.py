"""Unit tests for contract enforcement and the quality checks."""

import json
from datetime import date, datetime
from pathlib import Path

import pytest

from pipeline_lib import quality as q
from pipeline_lib.contracts import ContractViolation, enforce_contract, load_contract, spark_schema

CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "spark" / "pipeline_lib" / "contracts"


# --------------------------------------------------------------------- contracts
@pytest.mark.parametrize("path", sorted(CONTRACTS_DIR.glob("*.json")), ids=lambda p: p.stem)
def test_every_contract_is_valid(path):
    fields = json.loads(path.read_text())
    names = [f["name"] for f in fields]
    assert len(names) == len(set(names)), "duplicate column names"
    for f in fields:
        assert f["type"] in {"STRING", "INTEGER", "FLOAT", "BOOLEAN", "DATE", "TIMESTAMP"}
        assert f["mode"] in {"REQUIRED", "NULLABLE"}
    spark_schema(path.stem)  # converts without error


def _store_rows(spark, rows):
    return spark.createDataFrame(rows, "store_id string, state_id string, first_sale_date date, last_sale_date date")


def test_contract_accepts_matching_frame(spark):
    df = _store_rows(spark, [("CA_1", "CA", date(2016, 1, 1), date(2016, 1, 10))])
    out = enforce_contract(spark, df, "dim_store")
    assert out.schema["store_id"].nullable is False  # REQUIRED -> non-nullable
    assert out.count() == 1


def test_contract_rejects_missing_column(spark):
    df = _store_rows(spark, [("CA_1", "CA", None, None)]).drop("state_id")
    with pytest.raises(ContractViolation, match="missing columns"):
        enforce_contract(spark, df, "dim_store")


def test_contract_rejects_wrong_type(spark):
    df = spark.createDataFrame(
        [("CA_1", "CA", "2016-01-01", None)],
        "store_id string, state_id string, first_sale_date string, last_sale_date date",
    )
    with pytest.raises(ContractViolation, match="wrong column types"):
        enforce_contract(spark, df, "dim_store")


def test_contract_rejects_null_in_required(spark):
    df = _store_rows(spark, [(None, "CA", None, None)])
    with pytest.raises(ContractViolation, match="NULLs in REQUIRED"):
        enforce_contract(spark, df, "dim_store")


def test_contract_loaded_from_package():
    assert load_contract("fct_daily_sales")[0]["name"] == "sale_date"


# ----------------------------------------------------------------------- quality
@pytest.fixture
def fct(spark):
    return spark.createDataFrame(
        [
            (date(2016, 1, 10), "CA_1", "A", 2, 2.5, 5.0, 30.0),
            (date(2016, 1, 10), "CA_2", "A", 1, 2.5, 2.5, None),  # weather missing
            (date(2016, 1, 10), "CA_9", "B", 1, 1.0, 9.0, 20.0),  # bad store, bad revenue
            (date(2016, 1, 10), "CA_9", "B", 1, 1.0, 9.0, 20.0),  # duplicate key
        ],
        "sale_date date, store_id string, item_id string, units long, sell_price double, "
        "revenue double, temp_max_c double",
    )


def test_quality_checks_catch_problems(spark, fct):
    assert q.partition_not_empty(fct, "fct").passed
    assert q.unique_key(fct, "fct", ["sale_date", "store_id", "item_id"]).failed_rows == 1
    assert q.accepted_values(fct, "fct", "store_id", ["CA_1", "CA_2"]).failed_rows == 2
    assert q.revenue_consistent(fct).failed_rows == 2
    assert q.weather_present(fct).failed_rows == 1


def test_empty_partition_fails(spark, fct):
    result = q.partition_not_empty(fct.limit(0), "fct")
    assert not result.passed and result.status == "FAIL"


def test_referential_integrity(spark, fct):
    dim_item = spark.createDataFrame([("A",)], "item_id string")
    result = q.referential_integrity(fct, "item_id", dim_item, "item_id", "fct")
    assert result.failed_rows == 1  # item B has no parent row


def test_scd2_one_current_version(spark):
    history = spark.createDataFrame(
        [("CA_1", "A", True), ("CA_1", "B", True), ("CA_1", "B", True), ("CA_1", "C", False)],
        "store_id string, item_id string, is_current boolean",
    )
    # B has two current rows, C has none -> 2 bad keys
    assert q.scd2_one_current_version(history).failed_rows == 2
