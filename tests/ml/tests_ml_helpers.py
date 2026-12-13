"""Shared synthetic data for ML tests."""
import numpy as np
import pandas as pd


def synthetic_history(days=160, series=4, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-06-01", periods=days, freq="D")
    rows = []
    for i in range(series):
        base = 3 + 4 * i
        for d in dates:
            weekly = 1.4 if d.day_of_week >= 5 else 1.0
            rows.append({"store_id": "CA_1", "item_id": f"FOODS_3_{i:03d}", "date": d,
                         "units": float(rng.poisson(base * weekly)), "sell_price": 2.0 + i})
    cal = pd.DataFrame({"date": pd.date_range("2015-05-01", periods=days + 90, freq="D")})
    cal["is_snap_day"], cal["event_type"] = cal["date"].dt.day <= 10, None
    return pd.DataFrame(rows), cal
