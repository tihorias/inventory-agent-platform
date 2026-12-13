"""Model registry: versioned artifacts in GCS + Vertex AI Model Registry.

Two layers, on purpose:

1. GCS (the source of truth the pipelines read):
       gs://<models>/lgbm_demand/v<N>/model.txt        the model
       gs://<models>/lgbm_demand/v<N>/metadata.json    params, metrics, data window
       gs://<models>/lgbm_demand/champion.json         -> which version is live
   The forecast job only needs google-cloud-storage to find the champion,
   so the nightly pipeline doesn't depend on any Vertex API being up.

2. Vertex AI Model Registry (the catalogue people browse): every version is
   uploaded with labels and metrics in its description, and the live one
   carries the alias "champion". Vertex AI Experiments records each training
   run's parameters and metrics for comparison over time.

Vertex functions import google-cloud-aiplatform lazily: it lives only in the
MLOps virtualenv.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

MODEL_NAME = "lgbm_demand"
VERTEX_DISPLAY_NAME = "lgbm-demand"
CACHE_DIR = Path("/tmp/model-cache")


# -----------------------------------------------------------------------------
# GCS layer
# -----------------------------------------------------------------------------
def _bucket(project: str, bucket: str):
    from google.cloud import storage

    return storage.Client(project=project).bucket(bucket)


def read_champion(project: str, bucket: str, model: str = MODEL_NAME) -> dict | None:
    blob = _bucket(project, bucket).blob(f"{model}/champion.json")
    return json.loads(blob.download_as_text()) if blob.exists() else None


def list_versions(project: str, bucket: str, model: str = MODEL_NAME) -> list[int]:
    from google.cloud import storage

    names = {b.name for b in storage.Client(project=project).list_blobs(bucket, prefix=f"{model}/v")}
    return sorted({int(m.group(1)) for n in names if (m := re.match(rf"{model}/v(\d+)/", n))})


def next_version(project: str, bucket: str, model: str = MODEL_NAME) -> str:
    versions = list_versions(project, bucket, model)
    return f"v{(max(versions) + 1) if versions else 1}"


def save_version(project: str, bucket: str, version: str, model_file: str, metadata: dict,
                 model: str = MODEL_NAME, artifact_name: str = "model.txt") -> str:
    b = _bucket(project, bucket)
    b.blob(f"{model}/{version}/{artifact_name}").upload_from_filename(model_file)
    b.blob(f"{model}/{version}/metadata.json").upload_from_string(
        json.dumps(metadata, indent=2, default=str), content_type="application/json")
    return f"gs://{bucket}/{model}/{version}"


def read_metadata(project: str, bucket: str, version: str, model: str = MODEL_NAME) -> dict:
    return json.loads(_bucket(project, bucket).blob(f"{model}/{version}/metadata.json").download_as_text())


def set_champion(project: str, bucket: str, version: str, info: dict, model: str = MODEL_NAME) -> None:
    pointer = {"version": version, "model_uri": f"gs://{bucket}/{model}/{version}/model.txt", **info}
    _bucket(project, bucket).blob(f"{model}/champion.json").upload_from_string(
        json.dumps(pointer, indent=2, default=str), content_type="application/json")


def fetch_model(project: str, bucket: str, version: str, model: str = MODEL_NAME) -> str:
    """Download a version's model file once per process (cached on local disk)."""
    path = CACHE_DIR / model / version / "model.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _bucket(project, bucket).blob(f"{model}/{version}/model.txt").download_to_filename(str(path))
    return str(path)


def champion_model_file(project: str, bucket: str | None) -> tuple[str | None, str]:
    """(local model path, version) of the current champion. Falls back to the
    model bundled in the repo (v1) when no champion has been published."""
    if bucket:
        try:
            champ = read_champion(project, bucket)
            if champ:
                return fetch_model(project, bucket, champ["version"]), champ["version"]
        except Exception:  # registry unreachable: keep forecasting with the bundled model
            pass
    return None, "v1"


# -----------------------------------------------------------------------------
# Vertex AI layer
# -----------------------------------------------------------------------------
def _vertex(project: str, region: str, experiment: str | None = None):
    from google.cloud import aiplatform

    # experiment_tensorboard=False: we log scalar metrics only, so no Vertex TensorBoard
    # instance (billed by storage) is created behind the experiment.
    aiplatform.init(project=project, location=region, experiment=experiment, experiment_tensorboard=False)
    return aiplatform


def log_experiment(project: str, region: str, experiment: str, run_name: str,
                   params: dict, metrics: dict) -> str:
    """One Vertex AI Experiments run: parameters and metrics, comparable in the console."""
    aiplatform = _vertex(project, region, experiment)
    run_name = re.sub(r"[^a-z0-9-]", "-", run_name.lower())[:120]
    aiplatform.start_run(run_name)
    aiplatform.log_params({k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in params.items()})
    aiplatform.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
    aiplatform.end_run()
    return run_name


def register_vertex(project: str, region: str, artifact_uri: str, serving_image: str, version: str,
                    description: str, labels: dict, aliases: list[str] | None = None,
                    display_name: str = VERTEX_DISPLAY_NAME) -> str:
    """Upload a model version; new versions are added under the same model."""
    aiplatform = _vertex(project, region)
    existing = aiplatform.Model.list(filter=f'display_name="{display_name}"')
    model = aiplatform.Model.upload(
        display_name=display_name,
        parent_model=existing[0].resource_name if existing else None,
        artifact_uri=artifact_uri,
        serving_container_image_uri=serving_image,
        serving_container_predict_route="/predict",
        serving_container_health_route="/health",
        is_default_version=False,
        version_aliases=[a for a in (aliases or []) if a != "default"] + [version.replace(".", "-")],
        version_description=description[:1000],
        description="LightGBM daily demand model (28-day recursive forecast)",
        labels={k: re.sub(r"[^a-z0-9_-]", "-", str(v).lower())[:63] for k, v in labels.items()},
    )
    return f"{model.resource_name}@{model.version_id}"


def move_vertex_alias(project: str, region: str, version_alias: str, alias: str = "champion",
                      display_name: str = VERTEX_DISPLAY_NAME) -> None:
    """Point `alias` (e.g. champion) at the version tagged `version_alias`."""
    aiplatform = _vertex(project, region)
    from google.cloud.aiplatform.models import ModelRegistry

    existing = aiplatform.Model.list(filter=f'display_name="{display_name}"')
    if not existing:
        return
    registry = ModelRegistry(existing[0].resource_name)
    target = registry.get_version_info(version_alias.replace(".", "-"))
    for info in registry.list_versions():
        if alias in (info.version_aliases or []) and info.version_id != target.version_id:
            registry.remove_version_aliases([alias], info.version_id)
    registry.add_version_aliases([alias], target.version_id)
