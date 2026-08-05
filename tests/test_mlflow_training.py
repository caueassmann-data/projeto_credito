from __future__ import annotations

import mlflow

import src.model.mlflow_tracking as mlflow_tracking_module
from src.model import train as train_module
from src.model.registry import ModelRegistry


def test_train_and_compare_logs_to_mlflow_and_registers_model(tmp_path, monkeypatch, sample_customer_payload):
    # Redirect every generated artifact (model pkl, plots, MLflow store) to
    # tmp_path -- this must never touch the shipped models/*.pkl or the
    # real data/mlflow.db.
    monkeypatch.setattr(train_module, "MODEL_PKL", tmp_path / "model.pkl")
    monkeypatch.setattr(train_module, "MODEL_COLUMNS_PKL", tmp_path / "columns.pkl")
    monkeypatch.setattr(train_module, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(mlflow_tracking_module, "MLFLOW_DB_PATH", tmp_path / "mlflow.db")
    monkeypatch.setattr(mlflow_tracking_module, "MLFLOW_ARTIFACT_DIR", tmp_path / "mlartifacts")

    best_model_name = train_module.train_and_compare(log_to_mlflow=True)
    assert best_model_name in ("XGBoost", "RandomForest")

    # Two per-model comparison runs plus one "<winner>-selected" run.
    runs = mlflow.search_runs(experiment_names=["credit-risk-training"])
    assert len(runs) == 3
    assert "metrics.test_roc_auc" in runs.columns
    assert (runs["metrics.test_roc_auc"] > 0.5).all()

    # The winning model was registered and aliased "staging".
    monkeypatch.setenv("MODEL_SOURCE", "mlflow")
    registry = ModelRegistry.load()
    assert registry.source == "mlflow"
    assert registry.version == "1"
    assert len(registry.model_columns) == 30

    risk_score = registry.predict_risk(sample_customer_payload)
    assert 0.0 <= risk_score <= 1.0


def test_default_model_source_is_still_pkl(monkeypatch):
    monkeypatch.delenv("MODEL_SOURCE", raising=False)
    registry = ModelRegistry.load()
    assert registry.source == "pkl"
