"""Unit tests for pipeline_lib.transforms (pure DataFrame logic)."""

from datetime import date, datetime

import pytest

from pipeline_lib import transforms as t

TS1 = datetime(2026, 10, 10, 2, 0)
TS2 = datetime(2026, 10, 10, 3, 0)
LOADED = datetime(2026, 10, 10, 4, 0)


@pytest.fixture
def calendar(spark):
    rows = [
        # cal_date, wm_yr_wk, weekday, wday, month, year, d, ev1, evtype1, ev2, evtype2, snap_ca
        (date(2016, 1, 9), 11549, "Saturday", 1, 1, 2016, "d_1806", None, None, None, None, 0),
        (date(2016, 1, 10), 11549, "Sunday", 2, 1, 2016, "d_1807", "SuperBowl", "Sporting", None, None, 1),
        (date(2016, 1, 16), 11550, "Saturday", 1, 1, 2016, "d_1813", None, None, None, None, 0),
        (date(2016, 1, 23), 11551, "Saturday", 1, 1, 2016, "d_1820", None, None, None, None, 0),
    ]
    # Explicit schema (like the real bronze table): Spark can't infer the type
    # of a column whose sample values are all NULL.
    schema = (
        "cal_date date, wm_yr_wk long, weekday string, wday long, month long, year long, d string, "
        "event_name_1 string, event_type_1 string, event_name_2 string, event_type_2 string, snap_ca long"
    )
    return t.clean_calendar(spark.createDataFrame(rows, schema))


def test_clean_sales_dedupes_keeps_newest_and_fixes_units(spark):
    bronze = spark.createDataFrame(
        [
            # same key ingested twice: the newer copy (units=7) must win
            ("x", "foods_3_001 ", "FOODS_3", "FOODS", " ca_1", "CA", "d_1807", date(2016, 1, 10), 5, TS1, "f"),
            ("x", "FOODS_3_001", "FOODS_3", "FOODS", "CA_1", "CA", "d_1807", date(2016, 1, 10), 7, TS2, "f"),
            # negative units -> 0
            ("y", "FOODS_3_002", "FOODS_3", "FOODS", "CA_1", "CA", "d_1807", date(2016, 1, 10), -3, TS1, "f"),
        ],
        "id item_id dept_id cat_id store_id state_id d sale_date units _ingested_at _source_file".split(),
    )
    out = {r["item_id"]: r for r in t.clean_sales(bronze).collect()}
    assert len(out) == 2
    assert out["FOODS_3_001"]["units"] == 7  # newest copy kept, ids trimmed + uppercased
    assert out["FOODS_3_001"]["store_id"] == "CA_1"
    assert out["FOODS_3_002"]["units"] == 0


def test_clean_calendar_flags(calendar):
    by_day = {r["cal_date"]: r for r in calendar.collect()}
    assert by_day[date(2016, 1, 10)]["is_event_day"] is True
    assert by_day[date(2016, 1, 10)]["is_snap_day"] is True
    assert by_day[date(2016, 1, 9)]["is_event_day"] is False


def test_clean_prices_nulls_out_of_range(spark):
    bronze = spark.createDataFrame(
        [("CA_1", "A", 11549, 2.987), ("CA_1", "B", 11549, -1.0), ("CA_1", "C", 11549, 5000.0)],
        "store_id item_id wm_yr_wk sell_price".split(),
    )
    out = {r["item_id"]: r["sell_price"] for r in t.clean_prices(bronze).collect()}
    assert out == {"A": 2.99, "B": None, "C": None}


def test_price_history_is_scd2(spark, calendar):
    prices = spark.createDataFrame(
        [
            ("CA_1", "A", 11549, 2.98),
            ("CA_1", "A", 11550, 2.98),  # unchanged -> no new version
            ("CA_1", "A", 11551, 2.48),  # price drop -> new version
        ],
        "store_id item_id wm_yr_wk sell_price".split(),
    )
    history = t.build_price_history(prices, calendar, as_of=date(2016, 1, 31)).orderBy("valid_from").collect()

    assert [r["sell_price"] for r in history] == [2.98, 2.48]
    first, second = history
    assert first["valid_from"] == date(2016, 1, 9)
    assert first["valid_to"] == date(2016, 1, 22)  # day before the next version starts
    assert first["is_current"] is False
    assert second["valid_to"] is None and second["is_current"] is True


def test_price_history_respects_as_of(spark, calendar):
    prices = spark.createDataFrame(
        [("CA_1", "A", 11549, 2.98), ("CA_1", "A", 11551, 2.48)],
        "store_id item_id wm_yr_wk sell_price".split(),
    )
    # Week 11551 starts 2016-01-23, after as_of -> not in history yet.
    history = t.build_price_history(prices, calendar, as_of=date(2016, 1, 20)).collect()
    assert len(history) == 1 and history[0]["is_current"] is True


def test_fct_joins_price_calendar_weather(spark, calendar):
    sales = spark.createDataFrame(
        [(date(2016, 1, 10), "CA_1", "A", "FOODS_3", "FOODS", "CA", 3)],
        "sale_date store_id item_id dept_id cat_id state_id units".split(),
    )
    prices = spark.createDataFrame([("CA_1", "A", 11549, 2.5)], "store_id item_id wm_yr_wk sell_price".split())
    weather = spark.createDataFrame(
        [(date(2016, 1, 10), "LA", 31.0, 15.0, 0.0, True)],
        "weather_date location temp_max_c temp_min_c precipitation_mm is_hot_day".split(),
    )
    row = t.build_fct_daily_sales(sales, calendar, prices, weather, LOADED).first()
    assert row["revenue"] == 7.5
    assert row["is_event_day"] is True and row["is_hot_day"] is True
    assert row["temp_max_c"] == 31.0


def test_fct_keeps_sale_when_price_and_weather_missing(spark, calendar):
    sales = spark.createDataFrame(
        [(date(2016, 1, 10), "CA_1", "A", "FOODS_3", "FOODS", "CA", 3)],
        "sale_date store_id item_id dept_id cat_id state_id units".split(),
    )
    empty_prices = spark.createDataFrame([], "store_id string, item_id string, wm_yr_wk long, sell_price double")
    empty_weather = spark.createDataFrame(
        [], "weather_date date, location string, temp_max_c double, temp_min_c double, "
        "precipitation_mm double, is_hot_day boolean"
    )
    rows = t.build_fct_daily_sales(sales, calendar, empty_prices, empty_weather, LOADED).collect()
    assert len(rows) == 1  # LEFT joins: the sale is never dropped
    assert rows[0]["sell_price"] is None and rows[0]["revenue"] is None


def test_every_gold_table_matches_its_contract(spark, calendar):
    """End-to-end (locally): build ALL gold tables and enforce their contracts.

    Catches drift between the transforms and contracts/*.json (a renamed
    column, an int that should be a long...) before anything runs on Dataproc.
    """
    from pipeline_lib.contracts import enforce_contract

    sales = spark.createDataFrame(
        [(date(2016, 1, 10), "CA_1", "A", "FOODS_3", "FOODS", "CA", 3),
         (date(2016, 1, 10), "CA_2", "B", "FOODS_3", "FOODS", "CA", 0)],
        "sale_date date, store_id string, item_id string, dept_id string, cat_id string, state_id string, units long",
    )
    prices = spark.createDataFrame(
        [("CA_1", "A", 11549, 2.5), ("CA_2", "B", 11549, 1.0)],
        "store_id string, item_id string, wm_yr_wk long, sell_price double",
    )
    weather = spark.createDataFrame(
        [(date(2016, 1, 10), "LA", 21.0, 10.0, 0.0, False)],
        "weather_date date, location string, temp_max_c double, temp_min_c double, "
        "precipitation_mm double, is_hot_day boolean",
    )
    fct = t.build_fct_daily_sales(sales, calendar, prices, weather, LOADED)
    history = t.build_price_history(prices, calendar, date(2016, 1, 10))
    gold = {
        "fct_daily_sales": fct,
        "agg_daily_store_sales": t.build_agg_daily_store_sales(fct, LOADED),
        "dim_date": t.build_dim_date(calendar),
        "dim_store": t.build_dim_store(sales),
        "dim_item": t.build_dim_item(sales, history),
        "dim_item_price_history": history,
    }
    for table, df in gold.items():
        assert enforce_contract(spark, df, table).count() > 0, table
