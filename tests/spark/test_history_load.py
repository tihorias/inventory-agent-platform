"""The historical load's read pattern: partition-pruned reads of the source
archive (date=YYYY-MM-DD folders) feeding the SAME transforms and contracts
as the daily job."""

from datetime import date, datetime

import pandas as pd
from pyspark.sql import functions as F

from pipeline_lib import transforms as t
from pipeline_lib.contracts import enforce_contract

LOADED = datetime(2026, 12, 13, 4, 0)


def _write_archive(root, days):
    """Mimic scripts/prepare_m5.py: one parquet file per day under date=..."""
    for d in days:
        df = pd.DataFrame({
            "id": ["FOODS_3_001_CA_1_evaluation", "FOODS_3_002_CA_2_evaluation"],
            "item_id": ["FOODS_3_001", "FOODS_3_002"], "dept_id": ["FOODS_3"] * 2,
            "cat_id": ["FOODS"] * 2, "store_id": ["CA_1", "CA_2"], "state_id": ["CA"] * 2,
            "d": ["d_x"] * 2, "sale_date": [pd.Timestamp(d)] * 2, "units": [3, 0],
        })
        folder = root / f"date={d.isoformat()}"
        folder.mkdir(parents=True)
        df.to_parquet(folder / "sales.parquet", index=False)


def test_range_read_prunes_and_builds_contract_valid_fact(spark, tmp_path):
    days = [date(2016, 1, 9), date(2016, 1, 10), date(2016, 1, 16), date(2016, 1, 23)]
    _write_archive(tmp_path, days)
    start, end = date(2016, 1, 10), date(2016, 1, 16)

    raw = (spark.read.option("basePath", str(tmp_path)).parquet(str(tmp_path))
           .where(F.col("date").between(F.lit(start), F.lit(end)))
           .withColumn("_ingested_at", F.lit(LOADED).cast("timestamp")))
    sales = t.clean_sales(raw)
    assert sorted(r.sale_date for r in sales.select("sale_date").distinct().collect()) == [start, end]

    calendar = t.clean_calendar(spark.createDataFrame(
        [(date(2016, 1, 10), 11549, "Sunday", 2, 1, 2016, "d_1", None, None, None, None, 1),
         (date(2016, 1, 16), 11550, "Saturday", 1, 1, 2016, "d_2", None, None, None, None, 0)],
        "cal_date date, wm_yr_wk long, weekday string, wday long, month long, year long, d string, "
        "event_name_1 string, event_type_1 string, event_name_2 string, event_type_2 string, snap_ca long"))
    prices = t.clean_prices(spark.createDataFrame(
        [("CA_1", "FOODS_3_001", 11549, 2.5), ("CA_1", "FOODS_3_001", 11550, 2.75)],
        "store_id string, item_id string, wm_yr_wk long, sell_price double"))
    weather = t.clean_weather(spark.createDataFrame(
        [(date(2016, 1, 10), "LA", 20.0, 10.0, 0.0, LOADED), (date(2016, 1, 16), "LA", 31.0, 15.0, 1.2, LOADED)],
        "weather_date date, location string, temp_max_c double, temp_min_c double, "
        "precipitation_mm double, _ingested_at timestamp"))

    fct = enforce_contract(spark, t.build_fct_daily_sales(sales, calendar, prices, weather, LOADED),
                           "fct_daily_sales")
    rows = {(r.sale_date, r.store_id): r for r in fct.collect()}
    assert len(rows) == 4
    assert rows[(date(2016, 1, 16), "CA_1")].revenue == 8.25     # 3 x 2.75: the week's price
    assert rows[(date(2016, 1, 16), "CA_1")].is_hot_day is True   # 31 C
