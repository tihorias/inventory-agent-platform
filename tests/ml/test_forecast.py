"""The vectorised forecaster must reproduce the original one-series code.

forecast_golden.json holds 2 real M5 series (90 days before the cutoff) and
the 28-day forecast the ORIGINAL inventory_core.forecasting produced for them.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inventory_ml import forecast

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "forecast_golden.json").read_text())


def _inputs(series=GOLDEN["series"]):
    history = pd.concat([
        pd.DataFrame({"store_id": s["store_id"], "item_id": s["item_id"],
                      "date": pd.to_datetime(s["dates"]), "units": s["units"]})
        for s in series
    ])
    prices = pd.DataFrame([{"store_id": s["store_id"], "item_id": s["item_id"],
                            "sell_price": s["price"]} for s in series])
    calendar = pd.DataFrame(GOLDEN["calendar"])
    return history, prices, calendar


def test_lightgbm_matches_original():
    history, prices, calendar = _inputs()
    cutoff = pd.Timestamp(GOLDEN["cutoff"])
    wide, _ = forecast.to_matrix(history, cutoff)
    got = forecast.lightgbm_forecast(wide, prices.set_index(["store_id", "item_id"])["sell_price"],
                                     calendar, cutoff)
    for s in GOLDEN["series"]:
        row = list(wide.index).index((s["store_id"], s["item_id"]))
        np.testing.assert_allclose(got[row], s["expected"], atol=1e-4)


def test_forecast_all_shape_and_selection():
    history, prices, calendar = _inputs()
    fc, sel = forecast.forecast_all(history, prices, calendar, GOLDEN["cutoff"])
    assert len(fc) == 2 * 28
    assert fc["horizon_day"].min() == 1 and fc["horizon_day"].max() == 28
    assert (fc["forecast_units"] >= 0).all()
    assert set(sel["method"]) <= set(forecast.METHODS)
    # 90 days of history >= 56, so the backtest ran and WAPEs are filled in.
    assert sel["wape_moving_average"].notna().all()


def test_short_history_falls_back_without_backtest():
    history, prices, calendar = _inputs()
    cutoff = pd.Timestamp(GOLDEN["cutoff"])
    short = history[history["date"] > cutoff - pd.Timedelta(days=30)]
    fc, sel = forecast.forecast_all(short, prices, calendar, cutoff)
    assert (sel["method"] == "lightgbm").all()
    assert sel["wape_lightgbm"].isna().all()


def test_calendar_must_cover_horizon():
    history, prices, calendar = _inputs()
    with pytest.raises(ValueError, match="Calendar does not cover"):
        forecast.forecast_all(history, prices, calendar.iloc[:-10], GOLDEN["cutoff"], select=False)
