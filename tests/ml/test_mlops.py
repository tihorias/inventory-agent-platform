"""Retraining and monitoring steps with the registry and BigQuery faked out."""
from datetime import date

import pandas as pd
import pytest

from inventory_ml import mlops
from inventory_ml.features import distribution_profile
from inventory_ml.warehouse import conform
from tests_ml_helpers import synthetic_history


class FakeWH:
    def __init__(self, answers=None):
        self.answers = list(answers or [])
        self.appended, self.partitions = [], {}

    def table(self, layer, name):
        return f"{layer}.{name}"

    def query(self, sql, _fast=False, **params):
        return self.answers.pop(0)

    def append(self, df, layer, table):
        self.appended.append((table, conform(df, table)))

    def write_partition(self, df, layer, table, day):
        self.partitions[(table, day)] = conform(df, table)


@pytest.fixture
def fake_registry(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setattr(mlops.registry, "next_version", lambda *a, **k: "v2")
    monkeypatch.setattr(mlops.registry, "save_version",
                        lambda p, b, v, f, meta, **k: calls.setdefault("saved", (v, meta)) and f"gs://{b}/x/{v}")
    monkeypatch.setattr(mlops.registry, "log_experiment", lambda *a, **k: "run-1")
    monkeypatch.setattr(mlops.registry, "register_vertex", lambda *a, **k: "projects/p/models/1@2")
    monkeypatch.setattr(mlops.registry, "set_champion", lambda p, b, v, info: calls.setdefault("champion", v))
    monkeypatch.setattr(mlops.registry, "move_vertex_alias", lambda *a, **k: calls.setdefault("alias", a[2]))
    return calls


CFG = {"project": "p", "models_bucket": "b", "region": "us-central1", "serving_image": "img",
       "num_boost_round": 40}


def test_train_challenger_then_promote(monkeypatch, fake_registry):
    history, cal = synthetic_history()
    monkeypatch.setattr(mlops, "load_history", lambda wh: (history, cal))
    wh = FakeWH()
    monkeypatch.setattr(mlops, "_wh", lambda cfg: wh)

    chal = mlops.train_challenger(CFG)
    assert chal["version"] == "v2" and chal["cutoff"] == str(mlops.holdout_cutoff(history))
    assert fake_registry["saved"][1]["reference"]["units"]["edges"]

    champion = {"version": "v1", "metrics": {**chal["metrics"], "wape": chal["metrics"]["wape"] * 1.5}}
    out = mlops.decide_and_register(CFG, chal, champion)
    assert out["promoted"] and fake_registry["champion"] == "v2" and fake_registry["alias"] == "v2"
    table, rows = wh.appended[0]
    assert table == "model_evaluations" and list(rows["role"]) == ["challenger", "champion"]
    assert rows["promoted"].tolist() == [True, False]


def test_no_promotion_when_champion_is_better(monkeypatch, fake_registry):
    wh = FakeWH()
    monkeypatch.setattr(mlops, "_wh", lambda cfg: wh)
    m = {"wape": 0.5, "bias": 0.0, "mae": 1.0, "series": 4, "wape_week1": 0.4}
    chal = {"version": "v3", "uri": "gs://b/x/v3", "cutoff": "2016-02-15", "metrics": m, "train_start": "2015-01-29",
            "train_end": "2016-02-15", "train_rows": 10, "params": {}, "num_boost_round": 10}
    out = mlops.decide_and_register(CFG, chal, {"version": "v2", "metrics": {**m, "wape": 0.45}})
    assert not out["promoted"] and "champion" not in fake_registry


def test_drift_statuses():
    ref = distribution_profile(pd.Series([1, 2, 3, 4, 5, 6, 7, 8] * 50))
    meta = {"model_version": "v2", "metrics": {"wape_week1": 0.40},
            "reference": {"units": ref, "sell_price": distribution_profile(pd.Series([2.0, 3.0] * 50))}}
    acc = pd.DataFrame({"wape": [0.52], "days": [7]})                   # 0.52 / 0.40 = 1.3 -> ALERT
    recent = pd.DataFrame({"units": [1, 2, 3, 4, 5, 6, 7, 8] * 10, "sell_price": [2.0, 3.0] * 40})
    out = mlops.drift_for_day(FakeWH([acc, recent]), date(2016, 3, 14), meta)
    status = dict(zip(out["metric"], out["status"]))
    assert status == {"forecast_wape_ratio_7d": "ALERT", "psi_units": "OK", "psi_sell_price": "OK"}
    conform(out, "drift_metrics")  # matches its contract


def test_catch_up_pushes_only_the_newest_day(monkeypatch):
    """A monitoring run covering several days (after make catch-up) writes every
    day to BigQuery but pushes one point per metric to Cloud Monitoring, which
    rejects back-dated or rapid repeated points. A push failure must not fail
    the run: BigQuery is the source of truth."""
    wh = FakeWH()
    pushed = []
    monkeypatch.setattr(mlops, "_wh", lambda cfg: wh)
    monkeypatch.setattr(mlops.registry, "read_champion", lambda *a: {"version": "v2"})
    monkeypatch.setattr(mlops.registry, "read_metadata", lambda *a: {"model_version": "v2"})
    monkeypatch.setattr(mlops, "accuracy_for_day", lambda wh, d: pd.DataFrame())

    def drift(wh, d, meta):
        return pd.DataFrame([{"as_of_date": d, "metric": "psi_units", "value": 0.3, "warn_threshold": 0.1,
                              "alert_threshold": 0.25, "status": "ALERT", "details": "", "model_version": "v2"}])

    def push(project, env, df):
        pushed.append(df["as_of_date"].iloc[0])
        raise RuntimeError("Cloud Monitoring unavailable")

    monkeypatch.setattr(mlops, "drift_for_day", drift)
    monkeypatch.setattr(mlops, "push_metrics", push)
    out = mlops.monitor_days({"project": "p", "models_bucket": "b"}, ["2016-03-14", "2016-03-12", "2016-03-13"])
    assert out["status"] == "ALERT"
    assert pushed == [date(2016, 3, 14)]
    assert {day for (table, day) in wh.partitions if table == "drift_metrics"} == {
        date(2016, 3, 12), date(2016, 3, 13), date(2016, 3, 14)}


@pytest.mark.parametrize("status, age, expected", [
    ("OK", None, "stale"),        # never trained
    ("OK", 2.0, None),            # fresh model, no drift
    ("ALERT", 1.0, None),         # drift, but inside the 3-day cooldown
    ("ALERT", 3.5, "drift"),      # drift after the cooldown
    ("WARN", 6.9, None),          # WARN alone never retrains
    ("OK", 7.0, "stale"),         # a week old: the "weekly" retrain
    ("ALERT", 9.0, "drift"),      # drift wins as the reason when both apply
])
def test_retraining_reason(status, age, expected):
    assert mlops.retraining_reason(status, age) == expected
