"""Loads the trained model and its expected column list exactly once.

Used by the API (loaded at startup via FastAPI's lifespan handler, not
per-request) and by any script/test that needs predictions without
re-reading the pickle files from disk on every call.

Two loading paths, selected by the ``MODEL_SOURCE`` environment variable:

- ``"pkl"`` (default): reads ``models/*.pkl`` directly -- the currently
  shipped, non-retrained model this refactor deliberately preserves.
- ``"mlflow"``: loads whichever version the ``"staging"`` alias points to
  in the local MLflow Model Registry (see ``src.model.mlflow_tracking``
  and ``src.model.train``). This exists so a freshly trained candidate
  (``python -m src.model.train``) can be evaluated end-to-end through the
  API without ever touching the shipped ``.pkl`` files -- switching back
  is just unsetting the environment variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import joblib
import pandas as pd

from src.features.engineering import build_model_features
from src.paths import MODEL_COLUMNS_PKL, MODEL_PKL

DECISION_THRESHOLD = 0.15


@dataclass
class ModelRegistry:
    model: object
    model_columns: list[str]
    source: str = "pkl"
    version: str = "unversioned"

    @classmethod
    def load(cls) -> ModelRegistry:
        source = os.environ.get("MODEL_SOURCE", "pkl")
        if source == "mlflow":
            return cls._load_from_mlflow()
        return cls._load_from_pkl()

    @classmethod
    def _load_from_pkl(cls) -> ModelRegistry:
        model = joblib.load(MODEL_PKL)
        model_columns = joblib.load(MODEL_COLUMNS_PKL)
        return cls(model=model, model_columns=model_columns, source="pkl", version="unversioned")

    @classmethod
    def _load_from_mlflow(cls, alias: str = "staging") -> ModelRegistry:
        # Imported lazily: MLflow is only needed on this opt-in path, kept
        # out of the default startup cost of the "pkl" path.
        import json

        import mlflow

        from src.model.mlflow_tracking import configure_mlflow, get_client, latest_model_version
        from src.paths import MLFLOW_MODEL_NAME

        configure_mlflow()
        client = get_client()
        version = latest_model_version(client, alias=alias, model_name=MLFLOW_MODEL_NAME)

        model = mlflow.sklearn.load_model(f"models:/{MLFLOW_MODEL_NAME}@{alias}")

        run_id = client.get_model_version(MLFLOW_MODEL_NAME, version).run_id
        columns_path = client.download_artifacts(run_id, "model_columns.json")
        with open(columns_path, encoding="utf-8") as f:
            model_columns = json.load(f)["columns"]

        return cls(model=model, model_columns=model_columns, source="mlflow", version=version)

    def predict_risk(self, customer: dict) -> float:
        """Return the model's predicted probability of default for one customer."""
        features = build_model_features(customer, model_columns=self.model_columns)
        return float(self.model.predict_proba(features)[0][1])

    def decide(self, risk_score: float, threshold: float = DECISION_THRESHOLD) -> str:
        return "denied" if risk_score > threshold else "approved"

    def feature_importances(self) -> pd.Series:
        return pd.Series(self.model.feature_importances_, index=self.model_columns)
