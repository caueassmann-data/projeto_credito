"""Loads the trained model and its expected column list exactly once.

Used by the API (loaded at startup via FastAPI's lifespan handler, not
per-request) and by any script/test that needs predictions without
re-reading the pickle files from disk on every call.
"""

from __future__ import annotations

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
        model = joblib.load(MODEL_PKL)
        model_columns = joblib.load(MODEL_COLUMNS_PKL)
        return cls(model=model, model_columns=model_columns, source="pkl", version="unversioned")

    def predict_risk(self, customer: dict) -> float:
        """Return the model's predicted probability of default for one customer."""
        features = build_model_features(customer, model_columns=self.model_columns)
        return float(self.model.predict_proba(features)[0][1])

    def decide(self, risk_score: float, threshold: float = DECISION_THRESHOLD) -> str:
        return "denied" if risk_score > threshold else "approved"

    def feature_importances(self) -> pd.Series:
        return pd.Series(self.model.feature_importances_, index=self.model_columns)
