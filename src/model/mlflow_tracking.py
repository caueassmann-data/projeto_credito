"""MLflow tracking/registry setup shared by training and model loading.

Uses a local SQLite backend store (``data/mlflow.db``) for run/param/metric
metadata and the Model Registry, with model artifacts written to
``data/mlartifacts/``. This is a fully local, zero-infrastructure setup --
no MLflow server required -- but it's also the reason MLflow was chosen
over going straight to a managed platform: Azure ML's own tracking API
*is* the MLflow tracking API, so the only thing that would change to
point this at a managed Azure ML workspace later is the tracking URI
below, not the training/logging code itself.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from src.paths import MLFLOW_ARTIFACT_DIR, MLFLOW_DB_PATH, MLFLOW_EXPERIMENT_NAME, MLFLOW_MODEL_NAME


def configure_mlflow(db_path: Path | None = None, artifact_dir: Path | None = None) -> None:
    """Point MLflow at the local tracking store and select the project's
    experiment, creating it (with an explicit artifact location) on first
    use. ``db_path``/``artifact_dir`` overrides exist for tests, so they
    don't need to touch the real ``data/mlflow.db``."""
    db_path = db_path or MLFLOW_DB_PATH
    artifact_dir = artifact_dir or MLFLOW_ARTIFACT_DIR
    artifact_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT_NAME, artifact_location=artifact_dir.resolve().as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def get_client() -> MlflowClient:
    return MlflowClient()


def latest_model_version(client: MlflowClient, alias: str = "staging", model_name: str = MLFLOW_MODEL_NAME) -> str:
    """Return the model version currently pointed to by ``alias``
    (defaults to the ``"staging"`` alias set by ``src.model.train``)."""
    version = client.get_model_version_by_alias(model_name, alias)
    return str(version.version)
