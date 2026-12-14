"""A/B test the overdue-order rule on real replayed days.

    python scripts/compare_guard.py --project inventory-agent-sai-2026 --days 14

Reads actual sales and the stored 28-day forecasts from BigQuery for the last
N simulated days, replays them under each rule variant (trusting late orders
or not; with or without the Day 4 gap rule), prints
the comparison and, with --write-bq, stores it in <env>_ops.policy_experiments.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
from inventory_ml.experiments import compare  # noqa: E402
from inventory_ml.policy import QNetwork  # noqa: E402
from inventory_ml.warehouse import Warehouse  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", required=True)
    p.add_argument("--env", default="dev")
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--write-bq", action="store_true")
    args = p.parse_args()

    wh = Warehouse(args.project, args.env)
    last = wh.query(f"SELECT MAX(as_of_date) AS d FROM {wh.table('gold', 'demand_forecast')}")["d"].iloc[0]
    last = pd.Timestamp(str(last)).date()
    days = [last - timedelta(days=i) for i in range(args.days - 1, -1, -1)]
    start = days[0]

    sales = wh.query(f"""SELECT sale_date, store_id, item_id, units FROM {wh.table('gold', 'fct_daily_sales')}
                         WHERE sale_date BETWEEN @s AND @e""", s=start, e=last)
    sales["sale_date"] = pd.to_datetime(sales["sale_date"].astype(str)).dt.date
    fc = wh.query(f"""SELECT as_of_date, store_id, item_id, horizon_day, forecast_units
                      FROM {wh.table('gold', 'demand_forecast')} WHERE as_of_date BETWEEN @s AND @e""",
                  s=start, e=last)
    fc["as_of_date"] = pd.to_datetime(fc["as_of_date"].astype(str)).dt.date
    missing = sorted(set(days) - set(fc["as_of_date"]))
    if missing:
        sys.exit(f"No stored forecasts for {missing}; run inventory_agent_pipeline for those days first.")
    seed = wh.query(f"""SELECT store_id, item_id, AVG(units) AS avg_daily_units
                        FROM {wh.table('gold', 'fct_daily_sales')}
                        WHERE sale_date BETWEEN @s AND @e GROUP BY 1, 2""",
                    s=start - timedelta(days=27), e=start)

    demand = {d: g.drop(columns="sale_date") for d, g in sales.groupby("sale_date")}
    forecasts = {d: g.drop(columns="as_of_date") for d, g in fc.groupby("as_of_date")}
    result = compare(days, demand, forecasts, seed, QNetwork(), {
        "trust_overdue (before)": {"trust_overdue": True},
        "distrust_overdue (after)": {"trust_overdue": False},
        "distrust_overdue + gap_rule": {"trust_overdue": False, "gap_rule": True},
    })
    pd.set_option("display.width", 160)
    print(f"\nReplayed {len(days)} days ({start} .. {last}), {sales.store_id.nunique()} stores\n")
    print(result.to_string(index=False))

    if args.write_bq:
        result.insert(0, "experiment_id", f"guard-rules-{uuid.uuid4().hex[:8]}")
        result.insert(1, "run_at", datetime.now(timezone.utc))
        result["start_date"], result["end_date"] = start, last
        wh.append(result, "ops", "policy_experiments")
        print(f"\nStored in {args.env}_ops.policy_experiments")


if __name__ == "__main__":
    main()
