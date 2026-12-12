"""Pure transformations: bronze -> silver -> gold.

Every function takes DataFrames and returns a DataFrame. None of them read or
write storage. That separation is what makes them unit-testable with a local
SparkSession (see tests/spark/) - no GCP needed.

A note on Spark 4: ANSI SQL mode is ON by default, so invalid casts or
arithmetic errors raise instead of quietly producing NULL. That's stricter,
and it's what we want in a pipeline.
"""

from __future__ import annotations

from datetime import date, datetime

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

# =============================================================================
# SILVER: cleaned, typed, de-duplicated
# =============================================================================


def clean_sales(bronze: DataFrame) -> DataFrame:
    """bronze.sales_raw -> silver sales. One row per (sale_date, store, item).

    - Trim/uppercase ids so joins never fail on stray whitespace or case.
    - NULL or negative units -> 0 (M5 has none, but real feeds do).
    - De-duplicate: if a row was ingested more than once, keep the newest copy.
      Bronze may contain duplicates; silver guarantees it doesn't.
    """
    cleaned = bronze.select(
        F.col("sale_date").cast("date").alias("sale_date"),
        F.upper(F.trim("store_id")).alias("store_id"),
        F.upper(F.trim("item_id")).alias("item_id"),
        F.upper(F.trim("dept_id")).alias("dept_id"),
        F.upper(F.trim("cat_id")).alias("cat_id"),
        F.upper(F.trim("state_id")).alias("state_id"),
        F.greatest(F.coalesce(F.col("units").cast("long"), F.lit(0)), F.lit(0)).alias("units"),
        F.col("_ingested_at"),
    )
    newest_first = Window.partitionBy("sale_date", "store_id", "item_id").orderBy(F.col("_ingested_at").desc())
    return (
        cleaned.withColumn("_rn", F.row_number().over(newest_first))
        .where(F.col("_rn") == 1)
        .drop("_rn", "_ingested_at")
    )


def clean_weather(bronze: DataFrame) -> DataFrame:
    """bronze.weather_raw -> silver weather with simple flags the agent can use."""
    newest_first = Window.partitionBy("weather_date").orderBy(F.col("_ingested_at").desc())
    return (
        bronze.withColumn("_rn", F.row_number().over(newest_first))
        .where(F.col("_rn") == 1)
        .select(
            F.col("weather_date").cast("date").alias("weather_date"),
            "location",
            F.col("temp_max_c").cast("double").alias("temp_max_c"),
            F.col("temp_min_c").cast("double").alias("temp_min_c"),
            F.coalesce(F.col("precipitation_mm").cast("double"), F.lit(0.0)).alias("precipitation_mm"),
        )
        .withColumn("is_hot_day", F.coalesce(F.col("temp_max_c") >= 30, F.lit(False)))  # 30 C = 86 F
    )


def clean_calendar(bronze: DataFrame) -> DataFrame:
    """bronze.calendar_raw -> silver calendar with events flattened to flags."""
    return bronze.select(
        F.col("cal_date").cast("date").alias("cal_date"),
        F.col("wm_yr_wk").cast("long").alias("wm_yr_wk"),
        "weekday",
        F.col("wday").cast("long").alias("wday"),
        F.col("month").cast("long").alias("month"),
        F.col("year").cast("long").alias("year"),
        F.col("event_name_1").alias("event_name"),
        F.col("event_type_1").alias("event_type"),
        (F.col("event_name_1").isNotNull() | F.col("event_name_2").isNotNull()).alias("is_event_day"),
        (F.coalesce(F.col("snap_ca"), F.lit(0)) == 1).alias("is_snap_day"),
    )


def clean_prices(bronze: DataFrame) -> DataFrame:
    """bronze.sell_prices_raw -> silver prices. Out-of-range prices become NULL."""
    price = F.col("sell_price").cast("double")
    return bronze.select(
        F.upper(F.trim("store_id")).alias("store_id"),
        F.upper(F.trim("item_id")).alias("item_id"),
        F.col("wm_yr_wk").cast("long").alias("wm_yr_wk"),
        F.when((price > 0) & (price < 1000), F.round(price, 2)).alias("sell_price"),
    )


# =============================================================================
# GOLD: star schema
# =============================================================================


def build_fct_daily_sales(
    sales: DataFrame,
    calendar: DataFrame,
    prices: DataFrame,
    weather: DataFrame,
    loaded_at: datetime,
) -> DataFrame:
    """FACT table. Grain: one row per (sale_date, store_id, item_id).

    Joins each sale to its calendar context, the weekly price that applied
    that day, and that day's weather. All LEFT joins: a missing price or
    weather row must never drop a sale.
    """
    cal = calendar.select("cal_date", "wm_yr_wk", "is_event_day", "is_snap_day")
    wx = weather.select("weather_date", "temp_max_c", "precipitation_mm", "is_hot_day")

    joined = (
        sales.join(cal, sales.sale_date == cal.cal_date, "left")
        .join(prices, ["store_id", "item_id", "wm_yr_wk"], "left")
        .join(wx, sales.sale_date == wx.weather_date, "left")
    )
    return joined.select(
        "sale_date",
        "store_id",
        "item_id",
        "dept_id",
        "units",
        "sell_price",
        F.round(F.col("units") * F.col("sell_price"), 2).alias("revenue"),
        F.coalesce("is_event_day", F.lit(False)).alias("is_event_day"),
        F.coalesce("is_snap_day", F.lit(False)).alias("is_snap_day"),
        "temp_max_c",
        "precipitation_mm",
        F.coalesce("is_hot_day", F.lit(False)).alias("is_hot_day"),
        F.lit(loaded_at).cast("timestamp").alias("_loaded_at"),
    )


def build_agg_daily_store_sales(fct: DataFrame, loaded_at: datetime) -> DataFrame:
    """Store-level daily KPIs, so the dashboard never scans the item-level fact."""
    return fct.groupBy("sale_date", "store_id").agg(
        F.sum("units").cast("long").alias("total_units"),
        F.round(F.sum("revenue"), 2).alias("total_revenue"),
        F.sum((F.col("units") > 0).cast("long")).alias("items_sold"),
        F.count("*").alias("items_tracked"),
        F.max("is_event_day").alias("is_event_day"),
        F.max("temp_max_c").alias("temp_max_c"),
    ).withColumn("_loaded_at", F.lit(loaded_at).cast("timestamp"))


def build_dim_date(calendar: DataFrame) -> DataFrame:
    """DATE dimension: slice sales by week, month, weekday, events, SNAP days."""
    return calendar.select(
        F.col("cal_date").alias("date_key"),
        "wm_yr_wk",
        "weekday",
        "wday",
        "month",
        "year",
        F.col("wday").isin(1, 2).alias("is_weekend"),  # M5: wday 1 = Saturday, 2 = Sunday
        "event_name",
        "event_type",
        "is_event_day",
        "is_snap_day",
    )


def build_dim_store(all_sales: DataFrame) -> DataFrame:
    """STORE dimension, built from every silver sales day ingested so far."""
    return all_sales.groupBy("store_id").agg(
        F.first("state_id", ignorenulls=True).alias("state_id"),
        F.min("sale_date").alias("first_sale_date"),
        F.max("sale_date").alias("last_sale_date"),
    )


def build_price_history(prices: DataFrame, calendar: DataFrame, as_of: date) -> DataFrame:
    """SCD TYPE 2 price history: one row per price VERSION per store and item.

        store  item         sell_price  valid_from  valid_to    is_current
        CA_1   FOODS_3_090  2.98        2016-01-02  2016-02-12  false
        CA_1   FOODS_3_090  2.48        2016-02-13  NULL        true

    How: order each item's weekly prices by week, keep only the weeks where
    the price CHANGED (compare with the previous week using lag), then each
    version is valid until the day before the next version starts (lead).

    Why rebuild it from source every run instead of updating it in place?
    It's DETERMINISTIC: the same inputs always give the same table, no matter
    the order runs happen in. That keeps re-runs and backfills safe - the
    same idempotency rule the rest of the pipeline follows.

    `as_of` limits history to weeks that have started by that date, so the
    history grows as the replay moves forward.
    """
    week_start = calendar.groupBy("wm_yr_wk").agg(F.min("cal_date").alias("week_start"))
    weekly = (
        prices.join(week_start, "wm_yr_wk")
        .where(F.col("week_start") <= F.lit(as_of))
        .where(F.col("sell_price").isNotNull())
    )

    by_week = Window.partitionBy("store_id", "item_id").orderBy("wm_yr_wk")
    changes = (
        weekly.withColumn("prev_price", F.lag("sell_price").over(by_week))
        .where(F.col("prev_price").isNull() | (F.col("prev_price") != F.col("sell_price")))
    )

    next_start = F.lead("week_start").over(Window.partitionBy("store_id", "item_id").orderBy("wm_yr_wk"))
    return (
        changes.withColumn("next_start", next_start)
        .select(
            "store_id",
            "item_id",
            "sell_price",
            F.col("week_start").alias("valid_from"),
            F.date_sub("next_start", 1).alias("valid_to"),
            F.col("next_start").isNull().alias("is_current"),
            F.col("wm_yr_wk").alias("first_week"),
        )
    )


def build_dim_item(all_sales: DataFrame, price_history: DataFrame) -> DataFrame:
    """ITEM dimension with each item's CURRENT average price across stores."""
    items = all_sales.groupBy("item_id").agg(
        F.first("dept_id", ignorenulls=True).alias("dept_id"),
        F.first("cat_id", ignorenulls=True).alias("cat_id"),
    )
    current = (
        price_history.where("is_current")
        .groupBy("item_id")
        .agg(
            F.round(F.avg("sell_price"), 2).alias("current_avg_price"),
            F.count("*").alias("stores_with_price"),
        )
    )
    return items.join(current, "item_id", "left").select(
        "item_id",
        "dept_id",
        "cat_id",
        "current_avg_price",
        F.coalesce("stores_with_price", F.lit(0)).cast("long").alias("stores_with_price"),
    )
