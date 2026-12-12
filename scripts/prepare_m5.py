"""
prepare_m5.py - one-time preparation of the M5 dataset for the replay.

Run ONCE on your laptop after `terraform apply`. It:

  1. Reads the three Kaggle M5 CSVs from data/m5/.
  2. Keeps a manageable subset: California stores, FOODS category, the top-N
     items by total units sold (default 500). Small data = fast runs and a
     near-zero BigQuery bill, while still being real retail data.
  3. Reshapes sales from WIDE (one column per day: d_1 ... d_1941) to LONG
     (one row per item, store and day) - the shape a warehouse wants.
  4. Writes one parquet file per day to the lake bucket:
         gs://<lake>/source/m5_sales/date=YYYY-MM-DD/sales.parquet
     The Airflow DAG "receives" one of these files per run.
  5. Loads the static reference tables (calendar, sell prices) straight into
     the bronze BigQuery tables Terraform created.

Usage (from the repo root, with your virtualenv active):
    python scripts/prepare_m5.py --project YOUR_PROJECT --env dev
    python scripts/prepare_m5.py --project YOUR_PROJECT --env prod --skip-upload

Authentication: uses Application Default Credentials. Run once:
    gcloud auth application-default login
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from google.cloud import bigquery, storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("prepare_m5")

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the M5 subset for the replay pipeline.")
    parser.add_argument("--project", required=True, help="GCP project id")
    parser.add_argument("--env", default="dev", choices=["dev", "prod"], help="Which bronze datasets to load")
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "m5"), help="Folder with the Kaggle CSVs")
    parser.add_argument("--bucket", default=None, help="Lake bucket (default: <project>-lake)")
    parser.add_argument("--state", default="CA", help="M5 state to keep")
    parser.add_argument("--category", default="FOODS", help="M5 category to keep")
    parser.add_argument("--n-items", type=int, default=500, help="Keep the top-N items by units sold")
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Skip the per-day parquet upload (it is shared by dev and prod, so only needed once)",
    )
    return parser.parse_args()


# -----------------------------------------------------------------------------
# Step 1-3: read, subset, reshape
# -----------------------------------------------------------------------------
def load_subset(data_dir: Path, state: str, category: str, n_items: int):
    """Return (sales_long, calendar, prices) DataFrames for the chosen subset."""
    required = ["calendar.csv", "sales_train_evaluation.csv", "sell_prices.csv"]
    missing = [f for f in required if not (data_dir / f).exists()]
    if missing:
        sys.exit(f"Missing {missing} in {data_dir}. Download them from the Kaggle 'M5 Forecasting - Accuracy' competition.")

    log.info("Reading CSVs from %s", data_dir)
    calendar = pd.read_csv(data_dir / "calendar.csv", parse_dates=["date"])
    sales_wide = pd.read_csv(data_dir / "sales_train_evaluation.csv")
    prices = pd.read_csv(data_dir / "sell_prices.csv")

    # --- subset ---------------------------------------------------------------
    sales_wide = sales_wide[(sales_wide["state_id"] == state) & (sales_wide["cat_id"] == category)]

    # Rank items by total units across all days and stores in the state,
    # keep the busiest N. Busy items make for more interesting agent output
    # (real stockout risk, visible trends) than items that sell once a month.
    day_cols = [c for c in sales_wide.columns if c.startswith("d_")]
    item_totals = sales_wide.groupby("item_id")[day_cols].sum().sum(axis=1)
    top_items = item_totals.nlargest(n_items).index
    sales_wide = sales_wide[sales_wide["item_id"].isin(top_items)]
    log.info(
        "Subset: %s items x %s stores x %s days",
        sales_wide["item_id"].nunique(),
        sales_wide["store_id"].nunique(),
        len(day_cols),
    )

    # --- wide -> long ---------------------------------------------------------
    # melt() turns the 1,941 day columns into rows: (id, ..., d, units).
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    sales_long = sales_wide.melt(id_vars=id_cols, value_vars=day_cols, var_name="d", value_name="units")

    # Attach the real date for each "d_123" using the calendar.
    sales_long = sales_long.merge(calendar[["d", "date"]], on="d", how="left")
    sales_long = sales_long.rename(columns={"date": "sale_date"})
    sales_long["units"] = sales_long["units"].astype("int64")

    # --- reference tables -----------------------------------------------------
    store_ids = sales_wide["store_id"].unique()
    prices = prices[prices["store_id"].isin(store_ids) & prices["item_id"].isin(top_items)]

    calendar = calendar.rename(columns={"date": "cal_date", f"snap_{state}": f"snap_{state.lower()}"})
    calendar = calendar[
        [
            "cal_date", "wm_yr_wk", "weekday", "wday", "month", "year", "d",
            "event_name_1", "event_type_1", "event_name_2", "event_type_2", f"snap_{state.lower()}",
        ]
    ]
    return sales_long, calendar, prices


# -----------------------------------------------------------------------------
# Step 4: one parquet file per day -> Cloud Storage
# -----------------------------------------------------------------------------
def upload_daily_files(sales_long: pd.DataFrame, project: str, bucket_name: str) -> None:
    """Write each day's rows as its own parquet object (about 1,941 small files).

    Uploads run in parallel threads: each upload is network-bound, so 16
    threads finish roughly 16x faster than a simple loop.
    """
    client = storage.Client(project=project)
    bucket = client.bucket(bucket_name)
    columns = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d", "sale_date", "units"]

    def upload_one(day: pd.Timestamp, day_df: pd.DataFrame) -> str:
        path = f"source/m5_sales/date={day.date().isoformat()}/sales.parquet"
        payload = day_df[columns].to_parquet(index=False)  # bytes when no path is given
        bucket.blob(path).upload_from_string(payload, content_type="application/octet-stream")
        return path

    groups = list(sales_long.groupby("sale_date"))
    log.info("Uploading %s daily files to gs://%s/source/m5_sales/ ...", len(groups), bucket_name)

    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(upload_one, day, df) for day, df in groups]
        for i, future in enumerate(as_completed(futures), start=1):
            future.result()  # re-raises any upload error
            if i % 250 == 0 or i == len(futures):
                log.info("  %s / %s files uploaded", i, len(futures))


# -----------------------------------------------------------------------------
# Step 5: static reference tables -> bronze BigQuery tables
# -----------------------------------------------------------------------------
def load_reference_table(df: pd.DataFrame, project: str, table_ref: str) -> None:
    """Replace the whole table (WRITE_TRUNCATE) using its Terraform schema.

    Safe to run as many times as you like: same input -> same table.
    """
    client = bigquery.Client(project=project)
    schema = client.get_table(table_ref).schema
    df = df[[field.name for field in schema]].copy()

    # BigQuery DATE columns want python date objects, not timestamps.
    for field in schema:
        if field.field_type == "DATE":
            df[field.name] = pd.to_datetime(df[field.name]).dt.date

    job_config = bigquery.LoadJobConfig(schema=schema, write_disposition="WRITE_TRUNCATE")
    client.load_table_from_dataframe(df, table_ref, job_config=job_config).result()
    log.info("Loaded %s rows into %s", len(df), table_ref)


def main() -> None:
    args = parse_args()
    bucket = args.bucket or f"{args.project}-lake"

    sales_long, calendar, prices = load_subset(Path(args.data_dir), args.state, args.category, args.n_items)

    if not args.skip_upload:
        upload_daily_files(sales_long, args.project, bucket)

    dataset = f"{args.project}.{args.env}_bronze"
    load_reference_table(calendar, args.project, f"{dataset}.calendar_raw")
    load_reference_table(prices, args.project, f"{dataset}.sell_prices_raw")

    log.info("Done. Next: start Airflow and run a backfill (see README).")


if __name__ == "__main__":
    main()
