"""POS simulator: replays one M5 day as a live stream of sale events.

    python -m streaming.pos_simulator --project <id> [--date 2016-03-15] [--minutes 10]

By default it streams the day AFTER the latest day in gold, i.e. "today",
which the nightly batch hasn't loaded yet. The dashboard and the MCP tool
get_live_sales show it filling up; the next nightly batch run reconciles the
stream against the official daily file.

Every event goes through Pub/Sub's schema check (topic sale-events, Avro
schema sale-event-v1). --bad-events sends a few malformed messages to show
them being rejected at the front door instead of polluting the warehouse.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import time
from datetime import date, timedelta

import pandas as pd

from streaming.events import day_events, with_duplicates

log = logging.getLogger("pos_simulator")


def latest_gold_date(project: str, env: str) -> date:
    from google.cloud import bigquery

    row = next(iter(bigquery.Client(project=project).query(
        f"SELECT MAX(sale_date) d FROM `{project}.{env}_gold.fct_daily_sales`").result()))
    return row.d


def load_day(project: str, bucket: str, day: date) -> pd.DataFrame:
    from google.cloud import storage

    blob = storage.Client(project=project).bucket(bucket).blob(
        f"source/m5_sales/date={day.isoformat()}/sales.parquet")
    return pd.read_parquet(io.BytesIO(blob.download_as_bytes()))[["store_id", "item_id", "units"]]


def load_prices(project: str, env: str) -> dict:
    from google.cloud import bigquery

    rows = bigquery.Client(project=project).query(
        f"SELECT store_id, item_id, sell_price FROM `{project}.{env}_gold.dim_item_price_history` "
        "WHERE is_current").result()
    return {(r.store_id, r.item_id): r.sell_price for r in rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", required=True)
    p.add_argument("--env", default="dev")
    p.add_argument("--bucket", help="lake bucket (default <project>-lake)")
    p.add_argument("--topic", default="sale-events")
    p.add_argument("--date", help="M5 date to replay (default: latest gold day + 1)")
    p.add_argument("--minutes", type=float, default=10.0, help="compress the store day into this many minutes")
    p.add_argument("--duplicate-rate", type=float, default=0.03)
    p.add_argument("--bad-events", type=int, default=3)
    p.add_argument("--limit-stores", type=int, default=4)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from google.api_core import exceptions
    from google.cloud import pubsub_v1

    bucket = args.bucket or f"{args.project}-lake"
    day = date.fromisoformat(args.date) if args.date else latest_gold_date(args.project, args.env) + timedelta(days=1)
    sales = load_day(args.project, bucket, day)
    stores = sorted(sales["store_id"].unique())[: args.limit_stores]
    sales = sales[sales["store_id"].isin(stores)]
    events = with_duplicates(day_events(sales, day, load_prices(args.project, args.env)), args.duplicate_rate)
    log.info("Replaying %s: %d events (%d units, %.0f%% duplicates) over %.1f minutes",
             day, len(events), int(sales["units"].sum()), 100 * args.duplicate_rate, args.minutes)

    publisher = pubsub_v1.PublisherClient(batch_settings=pubsub_v1.types.BatchSettings(
        max_messages=500, max_latency=0.2))
    topic = publisher.topic_path(args.project, args.topic)

    # Malformed events first, so the rejection is visible immediately.
    rejected = 0
    for i in range(args.bad_events):
        bad = {"event_id": f"bad-{i}", "event_ts": "not-a-time", "store_id": "CA_1",
               "item_id": "FOODS_3_090", "units": "three", "unit_price": 1.0}
        try:
            publisher.publish(topic, json.dumps(bad).encode()).result(timeout=30)
        except (exceptions.InvalidArgument, exceptions.GoogleAPICallError) as exc:
            rejected += 1
            log.info("Rejected by the topic schema (as intended): %s", str(exc).split("\n")[0][:120])

    # Pace the day: each event is published when its (compressed) time comes.
    seconds_per_store_second = (args.minutes * 60) / (14 * 3600)
    start_wall = time.monotonic()
    first_ts = pd.Timestamp(events["event_ts"].iloc[0]) if len(events) else None
    futures = []
    for n, e in enumerate(events.to_dict("records"), 1):
        due = (pd.Timestamp(e["event_ts"]) - first_ts).total_seconds() * seconds_per_store_second
        sleep = due - (time.monotonic() - start_wall)
        if sleep > 0:
            time.sleep(sleep)
        futures.append(publisher.publish(topic, json.dumps(e).encode(), store_id=e["store_id"]))
        if n % 2000 == 0:
            log.info("%d/%d events published (store time %s)", n, len(events), e["event_ts"][11:16])
    for f in futures:
        f.result(timeout=60)
    log.info("Done: %d events published for %s, %d malformed rejected", len(events), day, rejected)


if __name__ == "__main__":
    main()
