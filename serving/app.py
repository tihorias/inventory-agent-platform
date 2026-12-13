"""Custom prediction container for the LightGBM demand model (Vertex AI).

The platform forecasts in BATCH inside Airflow, so this container is not on
the nightly path. It exists so every registered model version is deployable:
Vertex AI Model Registry needs a serving container, and with this one any
version can be put behind an online endpoint (e.g. for a what-if API) with
`model.deploy()`, no extra code.

Vertex's custom-container contract:
    AIP_STORAGE_URI   gs:// folder of the version's artifacts (model.txt)
    AIP_HTTP_PORT     port to listen on
    GET  /health      200 when ready
    POST /predict     {"instances": [{feature: value, ...}, ...]} -> {"predictions": [...]}
"""

import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import lightgbm as lgb
import pandas as pd

FEATURES = ["item_id", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28",
            "sell_price", "price_missing", "month", "day_of_week", "day_of_month",
            "is_weekend", "snap_CA", "event_type_1"]


def load_model():
    uri = os.environ.get("AIP_STORAGE_URI", "")
    path = os.environ.get("MODEL_FILE", "")
    if uri.startswith("gs://"):
        from google.cloud import storage

        bucket, _, prefix = uri[5:].partition("/")
        path = os.path.join(tempfile.mkdtemp(), "model.txt")
        storage.Client().bucket(bucket).blob(f"{prefix.rstrip('/')}/model.txt").download_to_filename(path)
    booster = lgb.Booster(model_file=path)
    items, events = booster.pandas_categorical
    return booster, list(items), list(events)


BOOSTER, ITEMS, EVENTS = load_model()


def predict(instances: list[dict]) -> list[float]:
    x = pd.DataFrame(instances)
    for col in FEATURES:
        if col not in x:
            x[col] = None
    x["item_id"] = pd.Categorical(x["item_id"].where(x["item_id"].isin(ITEMS)), categories=ITEMS)
    x["event_type_1"] = pd.Categorical(x["event_type_1"].fillna("None"), categories=EVENTS)
    return [max(float(v), 0.0) for v in BOOSTER.predict(x[FEATURES])]


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"status": "ok"}) if self.path == "/health" else self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/predict":
            return self._send(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            self._send(200, {"predictions": predict(body["instances"])})
        except Exception as exc:  # bad request: say why
            self._send(400, {"error": str(exc)})


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", int(os.environ.get("AIP_HTTP_PORT", "8080"))), Handler).serve_forever()
