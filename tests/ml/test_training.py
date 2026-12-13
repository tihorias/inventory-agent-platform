"""Training-side tests: no train/serve skew, evaluation and promotion rules."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inventory_ml import forecast
from inventory_ml.features import build_training_frame, distribution_profile, psi, to_model_matrix
from inventory_ml.training import decide, evaluate, metrics, train

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "forecast_golden.json").read_text())


def test_training_features_match_serving_features():
    """Features built from history (training) must equal the features the
    recursive forecaster builds for its first step (serving)."""
    cutoff = pd.Timestamp(GOLDEN["cutoff"])
    next_day = cutoff + pd.Timedelta(days=1)
    calendar = pd.DataFrame(GOLDEN["calendar"])
    hist, prices = [], {}
    for s in GOLDEN["series"]:
        dates = list(pd.to_datetime(s["dates"])) + [next_day]
        units = s["units"] + [0.0]  # target for next_day is irrelevant here
        hist.append(pd.DataFrame({"store_id": s["store_id"], "item_id": s["item_id"], "date": dates,
                                  "units": units, "sell_price": s["price"]}))
        prices[(s["store_id"], s["item_id"])] = s["price"]
    history = pd.concat(hist)

    frame = build_training_frame(history, calendar, drop_incomplete=False)
    row = frame[frame["date"] == next_day].sort_values(["store_id", "item_id"])
    booster, item_cats, _ = forecast.load_booster(forecast.model_path())
    trained_path = booster.predict(to_model_matrix(row, item_cats))

    wide, _ = forecast.to_matrix(history[history["date"] <= cutoff], cutoff)
    served = forecast.lightgbm_forecast(wide, pd.Series(prices), calendar, cutoff)[:, 0]
    order = [list(wide.index).index(k) for k in zip(row["store_id"], row["item_id"])]
    np.testing.assert_allclose(np.maximum(trained_path, 0), served[order], atol=1e-9)


def _synthetic(days=160, series=6, seed=0):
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


def test_train_and_evaluate_end_to_end(tmp_path):
    history, cal = _synthetic()
    cutoff = history["date"].max() - pd.Timedelta(days=28)
    res = train(history, cal, cutoff, str(tmp_path / "m.txt"), num_boost_round=60)
    assert res.train_rows > 0 and res.item_categories[0] == "FOODS_3_000"
    assert res.reference["units"]["edges"]
    m = evaluate(res.model_file, history, cal, cutoff)
    assert set(m) >= {"wape", "bias", "mae", "wape_week1", "wape_week4"}
    assert m["series"] == 6 and 0 < m["wape"] < 1   # learns the weekly pattern reasonably


def test_metrics_and_bias_sign():
    actual = np.array([[10.0, 10.0, np.nan]])
    m = metrics(np.array([[12.0, 12.0, 99.0]]), actual)
    assert m["wape"] == pytest.approx(0.2) and m["bias"] == pytest.approx(0.2)


@pytest.mark.parametrize("chal,champ,expected", [
    ({"wape": 0.50, "bias": 0.0}, {"wape": 0.60, "bias": 0.0}, True),
    ({"wape": 0.598, "bias": 0.0}, {"wape": 0.60, "bias": 0.0}, False),   # within the 1% margin
    ({"wape": 0.40, "bias": -0.40}, {"wape": 0.60, "bias": 0.0}, False),  # under-forecasts badly
    ({"wape": 0.70, "bias": 0.0}, None, True),                            # first model
])
def test_promotion_policy(chal, champ, expected):
    assert decide(chal, champ).promote is expected


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    ref = pd.Series(rng.poisson(5, 5000))
    prof = distribution_profile(ref)
    assert psi(prof, pd.Series(rng.poisson(5, 5000))) < 0.05
    assert psi(prof, pd.Series(rng.poisson(12, 5000))) > 0.25
