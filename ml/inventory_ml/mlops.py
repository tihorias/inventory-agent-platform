"""Retraining and monitoring steps run by Airflow (MLOps virtualenv).

    demand_model_training DAG:
        bootstrap_registry()   first run only: register the bundled v1 model
                               (and the DQN policy) as the starting champion
        train_challenger()     fit on all history except the last 28 days
        evaluate_champion()    score the current champion on the same 28 days
        decide_and_register()  promotion policy -> Vertex Experiments run,
                               Model Registry version + alias, champion pointer,
                               ops.model_evaluations

    model_monitoring DAG:
        monitor_day(d)         forecast accuracy for day d at every horizon,
                               drift vs the champion's training snapshot,
                               Cloud Monitoring metrics, ops tables
"""

from __future__ import annotations

import json
import logging
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import registry
from .features import psi
from .training import decide, evaluate, train
from .warehouse import Warehouse

log = logging.getLogger(__name__)
HOLDOUT_DAYS = 28
EXPERIMENT = "demand-forecast"
REPO_MODELS = Path(__file__).resolve().parent.parent / "models"


def _wh(cfg: dict) -> Warehouse:
    return Warehouse(cfg["project"], cfg.get("env", "dev"), cfg.get("bq_location", "US"))


def load_history(wh: Warehouse) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All gold sales (with price) and the calendar, as pandas (~900k rows)."""
    history = wh.query(f"""
        SELECT store_id, item_id, sale_date AS date, units, sell_price
        FROM {wh.table('gold', 'fct_daily_sales')}
    """, _fast=True)
    calendar = wh.query(f"SELECT date_key AS date, is_snap_day, event_type FROM {wh.table('gold', 'dim_date')}")
    history["date"] = pd.to_datetime(history["date"].astype(str))
    history["units"] = history["units"].astype(float)
    history["sell_price"] = history["sell_price"].astype(float)
    calendar["date"] = pd.to_datetime(calendar["date"].astype(str))
    return history, calendar


def holdout_cutoff(history: pd.DataFrame) -> date:
    return (history["date"].max() - pd.Timedelta(days=HOLDOUT_DAYS)).date()


# -----------------------------------------------------------------------------
# Training DAG steps
# -----------------------------------------------------------------------------
def bootstrap_registry(cfg: dict) -> dict:
    """Make sure a champion exists before the first challenger is trained."""
    project, bucket, region = cfg["project"], cfg["models_bucket"], cfg["region"]
    champ = registry.read_champion(project, bucket)
    if champ:
        return {"created": False, "champion": champ["version"]}
    meta = json.loads((REPO_MODELS / "lgbm_demand_v1.json").read_text())
    uri = registry.save_version(project, bucket, "v1", str(REPO_MODELS / "lgbm_demand_v1.txt"),
                                {**meta, "role": "baseline from the Inventory Optimization Agent notebook"})
    resource = registry.register_vertex(project, region, uri, cfg["serving_image"], "v1",
                                        "Baseline: notebook model, 90 CA_1 items", {"source": "notebook"},
                                        aliases=["champion"])
    registry.set_champion(project, bucket, "v1", {"promoted_at": datetime.now(timezone.utc).isoformat(),
                                                  "reason": "bootstrap baseline", "vertex": resource})
    # The DQN policy is not retrained here, but registering it puts every
    # model the platform uses in one catalogue.
    dqn_uri = registry.save_version(project, bucket, "v4b", str(REPO_MODELS / "dqn_v4_weights.npz"),
                                    json.loads((REPO_MODELS / "dqn_v4_metadata.json").read_text()),
                                    model="dqn_replenishment", artifact_name="weights.npz")
    registry.register_vertex(project, region, dqn_uri, cfg["serving_image"], "v4b",
                             "DQN replenishment policy (V4b, seed 3), NumPy weights",
                             {"source": "notebook", "kind": "rl-policy"}, aliases=["champion"],
                             display_name="dqn-replenishment")
    return {"created": True, "champion": "v1", "vertex": resource}


def train_challenger(cfg: dict) -> dict:
    wh = _wh(cfg)
    history, calendar = load_history(wh)
    cutoff = holdout_cutoff(history)
    version = registry.next_version(cfg["project"], cfg["models_bucket"])
    with tempfile.TemporaryDirectory() as tmp:
        result = train(history, calendar, cutoff, f"{tmp}/model.txt",
                       num_boost_round=int(cfg.get("num_boost_round", 600)))
        metrics = evaluate(result.model_file, history, calendar, cutoff)
        meta = {
            "model_name": registry.MODEL_NAME, "model_version": version, "trained_at": datetime.now(timezone.utc),
            "train_start": result.train_start, "train_end": result.train_end, "train_rows": result.train_rows,
            "holdout_cutoff": str(cutoff), "holdout_days": HOLDOUT_DAYS, "params": result.params,
            "num_boost_round": result.num_boost_round, "metrics": metrics,
            "feature_importance": result.feature_importance, "items": len(result.item_categories),
            "reference": result.reference,
        }
        uri = registry.save_version(cfg["project"], cfg["models_bucket"], version, result.model_file, meta)
    log.info("Challenger %s: %s", version, metrics)
    return {"version": version, "uri": uri, "cutoff": str(cutoff), "metrics": metrics,
            "train_start": result.train_start, "train_end": result.train_end, "train_rows": result.train_rows,
            "params": {k: v for k, v in result.params.items() if k != "verbose"},
            "num_boost_round": result.num_boost_round}


def evaluate_champion(cfg: dict, cutoff: str) -> dict:
    wh = _wh(cfg)
    history, calendar = load_history(wh)
    champ = registry.read_champion(cfg["project"], cfg["models_bucket"])
    version = champ["version"] if champ else "v1"
    model_file = (registry.fetch_model(cfg["project"], cfg["models_bucket"], version) if champ
                  else str(REPO_MODELS / "lgbm_demand_v1.txt"))
    metrics = evaluate(model_file, history, calendar, cutoff)
    log.info("Champion %s on the same holdout: %s", version, metrics)
    return {"version": version, "metrics": metrics}


def decide_and_register(cfg: dict, challenger: dict, champion: dict) -> dict:
    project, bucket, region = cfg["project"], cfg["models_bucket"], cfg["region"]
    decision = decide(challenger["metrics"], champion["metrics"],
                      float(cfg.get("min_improvement", 0.01)), float(cfg.get("max_abs_bias", 0.25)))
    run = registry.log_experiment(
        project, region, EXPERIMENT, f"{challenger['version']}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}",
        params={**challenger["params"], "num_boost_round": challenger["num_boost_round"],
                "train_start": challenger["train_start"], "train_end": challenger["train_end"],
                "train_rows": challenger["train_rows"], "champion_version": champion["version"]},
        metrics={**challenger["metrics"], "champion_wape": champion["metrics"]["wape"],
                 "promoted": int(decision.promote)},
    )
    resource = registry.register_vertex(
        project, region, challenger["uri"], cfg["serving_image"], challenger["version"],
        f"WAPE {challenger['metrics']['wape']:.4f} (champion {champion['version']}: "
        f"{champion['metrics']['wape']:.4f}). {decision.reason}",
        {"holdout_cutoff": challenger["cutoff"], "promoted": str(decision.promote).lower()},
        aliases=["challenger"])
    if decision.promote:
        registry.set_champion(project, bucket, challenger["version"], {
            "promoted_at": datetime.now(timezone.utc).isoformat(), "reason": decision.reason,
            "previous": champion["version"], "vertex": resource, "metrics": challenger["metrics"]})
        registry.move_vertex_alias(project, region, challenger["version"], "champion")

    now = datetime.now(timezone.utc)
    rows = []
    for role, info in (("challenger", challenger), ("champion", champion)):
        m = info["metrics"]
        rows.append({
            "evaluated_at": now, "model": registry.MODEL_NAME, "version": info["version"], "role": role,
            "holdout_cutoff": date.fromisoformat(challenger["cutoff"]),
            "wape": m["wape"], "bias": m["bias"], "mae": m["mae"],
            **{f"wape_week{w}": m.get(f"wape_week{w}") for w in range(1, 5)},
            "series": m["series"], "promoted": decision.promote and role == "challenger",
            "decision_reason": decision.reason, "vertex_resource": resource if role == "challenger" else None,
            "experiment_run": run, "train_rows": challenger["train_rows"] if role == "challenger" else None,
        })
    _wh(cfg).append(pd.DataFrame(rows), "ops", "model_evaluations")
    return {"promoted": decision.promote, "reason": decision.reason, "version": challenger["version"],
            "champion": challenger["version"] if decision.promote else champion["version"],
            "vertex": resource, "experiment_run": run}


# -----------------------------------------------------------------------------
# Monitoring
# -----------------------------------------------------------------------------
WAPE_RATIO_WARN, WAPE_RATIO_ALERT = 1.10, 1.25
PSI_WARN, PSI_ALERT = 0.10, 0.25


def accuracy_for_day(wh: Warehouse, d: date) -> pd.DataFrame:
    """How good were the forecasts made 1..28 days before `d`, now that `d` happened?"""
    df = wh.query(f"""
        SELECT f.horizon_day, f.model_version, f.method,
               SUM(a.units) AS actual_units, SUM(f.forecast_units) AS forecast_units,
               SUM(ABS(f.forecast_units - a.units)) AS abs_error, COUNT(*) AS series
        FROM {wh.table('gold', 'demand_forecast')} f
        JOIN {wh.table('gold', 'fct_daily_sales')} a
          ON a.sale_date = f.forecast_date AND a.store_id = f.store_id AND a.item_id = f.item_id
        WHERE f.forecast_date = @d AND f.as_of_date BETWEEN DATE_SUB(@d, INTERVAL 28 DAY) AND DATE_SUB(@d, INTERVAL 1 DAY)
        GROUP BY 1, 2, 3
    """, d=d)
    if df.empty:
        return df
    for c in ("actual_units", "forecast_units", "abs_error"):
        df[c] = df[c].astype(float)
    df.insert(0, "as_of_date", d)
    df["wape"] = (df["abs_error"] / df["actual_units"].clip(lower=1e-9)).round(5)
    df["bias"] = ((df["forecast_units"] - df["actual_units"]) / df["actual_units"].clip(lower=1e-9)).round(5)
    return df


def drift_for_day(wh: Warehouse, d: date, champion_meta: dict) -> pd.DataFrame:
    """Two kinds of drift, each with a status: OK / WARN / ALERT.

    performance drift: last 7 days' 1-7-day-ahead WAPE vs the WAPE the
                       champion achieved on its holdout (week 1)
    data drift:        PSI of last 7 days' units and prices vs the
                       champion's training snapshot
    """
    rows = []
    acc = wh.query(f"""
        SELECT SUM(abs_error) / NULLIF(SUM(actual_units), 0) AS wape, COUNT(DISTINCT as_of_date) AS days
        FROM {wh.table('ops', 'forecast_accuracy')}
        WHERE as_of_date BETWEEN DATE_SUB(@d, INTERVAL 6 DAY) AND @d AND horizon_day <= 7
    """, d=d)
    baseline = (champion_meta.get("metrics") or {}).get("wape_week1")
    live = acc["wape"].iloc[0] if len(acc) else None
    if live is not None and not pd.isna(live) and baseline:
        ratio = float(live) / float(baseline)
        rows.append(_drift_row(d, "forecast_wape_ratio_7d", ratio, WAPE_RATIO_WARN, WAPE_RATIO_ALERT,
                               f"live 1-7d WAPE {float(live):.4f} vs holdout {baseline:.4f} "
                               f"over {int(acc['days'].iloc[0])} days"))

    recent = wh.query(f"""
        SELECT units, sell_price FROM {wh.table('gold', 'fct_daily_sales')}
        WHERE sale_date BETWEEN DATE_SUB(@d, INTERVAL 6 DAY) AND @d
    """, d=d)
    ref = champion_meta.get("reference") or {}
    for col in ("units", "sell_price"):
        if ref.get(col) and len(recent):
            value = psi(ref[col], recent[col].astype(float))
            if not np.isnan(value):
                rows.append(_drift_row(d, f"psi_{col}", value, PSI_WARN, PSI_ALERT,
                                       f"last 7 days vs training data ({champion_meta.get('model_version')})"))
    out = pd.DataFrame(rows)
    if len(out):
        out["model_version"] = champion_meta.get("model_version", "v1")
    return out


def _drift_row(d, metric, value, warn, alert, details):
    status = "ALERT" if value > alert else "WARN" if value > warn else "OK"
    return {"as_of_date": d, "metric": metric, "value": round(float(value), 5), "warn_threshold": warn,
            "alert_threshold": alert, "status": status, "details": details}


def push_metrics(project: str, env: str, drift: pd.DataFrame) -> None:
    """Write drift values as Cloud Monitoring custom metrics (alert policies in
    Terraform watch them and email you)."""
    from google.cloud import monitoring_v3

    client = monitoring_v3.MetricServiceClient()
    now = datetime.now(timezone.utc)
    series = []
    for r in drift.itertuples():
        ts = monitoring_v3.TimeSeries()
        ts.metric.type = f"custom.googleapis.com/inventory/{r.metric}"
        ts.metric.labels["env"] = env
        ts.resource.type = "global"
        ts.resource.labels["project_id"] = project
        point = monitoring_v3.Point({"interval": {"end_time": {"seconds": int(now.timestamp())}},
                                     "value": {"double_value": float(r.value)}})
        ts.points = [point]
        series.append(ts)
    if series:
        client.create_time_series(name=f"projects/{project}", time_series=series)


def monitor_days(cfg: dict, days: list[str]) -> dict:
    wh = _wh(cfg)
    champ = registry.read_champion(cfg["project"], cfg["models_bucket"]) or {"version": "v1"}
    try:
        champion_meta = registry.read_metadata(cfg["project"], cfg["models_bucket"], champ["version"])
    except Exception:
        champion_meta = {"model_version": champ["version"]}
    worst = "OK"
    latest_drift = None
    for ds in sorted(days):
        d = date.fromisoformat(ds)
        acc = accuracy_for_day(wh, d)
        if len(acc):
            wh.write_partition(acc, "ops", "forecast_accuracy", d)
        drift = drift_for_day(wh, d, champion_meta)
        if len(drift):
            wh.write_partition(drift, "ops", "drift_metrics", d)
            latest_drift = drift
            for s in drift["status"]:
                worst = "ALERT" if "ALERT" in (worst, s) else "WARN" if "WARN" in (worst, s) else "OK"
        log.info("%s: accuracy rows %d, drift %s", d, len(acc), drift.to_dict("records") if len(drift) else "n/a")
    # Cloud Monitoring only accepts points stamped "now" (no back-dating) and at
    # most one point per series every few seconds, so after a catch-up that
    # covers several days only the newest day is pushed. The full day-by-day
    # history is in BigQuery (ops.drift_metrics), which the dashboard reads.
    if latest_drift is not None and cfg.get("push_metrics", True):
        try:
            push_metrics(cfg["project"], cfg.get("env", "dev"), latest_drift)
        except Exception as exc:  # BigQuery is the source of truth; don't fail the run
            log.warning("Could not push drift metrics to Cloud Monitoring: %s", exc)
    return {"days": days, "status": worst, "champion": champ["version"]}


def days_since_training(cfg: dict) -> float | None:
    """Days since the last training run (None if there has never been one)."""
    wh = _wh(cfg)
    df = wh.query(f"SELECT MAX(evaluated_at) AS t FROM {wh.table('ops', 'model_evaluations')}")
    t = df["t"].iloc[0] if len(df) else None
    if t is None or pd.isna(t):
        return None
    return round((pd.Timestamp.now(tz="UTC") - pd.Timestamp(t)).total_seconds() / 86400, 2)


def recently_trained(cfg: dict, days: int = 3) -> bool:
    """Cooldown: don't re-trigger training if a model was evaluated very recently."""
    age = days_since_training(cfg)
    return age is not None and age < days


def retraining_reason(status: str, age_days: float | None, cooldown_days: float = 3,
                      max_age_days: float = 7) -> str | None:
    """Why to retrain now, or None.

    drift - a drift check is at ALERT and the last training is older than the
            cooldown (so one bad week can't retrain every night)
    stale - the last training is a week old. This replaces a fixed Monday
            schedule: Airflow runs on a laptop that is often off at night, so
            "weekly" means "on the first day Airflow runs once a week has passed".
    """
    if age_days is None:
        return "stale"
    if status == "ALERT" and age_days >= cooldown_days:
        return "drift"
    if age_days >= max_age_days:
        return "stale"
    return None
