from __future__ import annotations

from src.model.registry import ModelRegistry


def test_registry_loads_existing_pickles():
    registry = ModelRegistry.load()
    assert registry.model is not None
    assert isinstance(registry.model_columns, list)
    assert len(registry.model_columns) == 30


def test_registry_accepts_schema_built_by_canonical_feature_module(sample_customer_payload):
    registry = ModelRegistry.load()
    risk_score = registry.predict_risk(sample_customer_payload)
    assert 0.0 <= risk_score <= 1.0


def test_decide_uses_15_percent_threshold():
    registry = ModelRegistry.load()
    assert registry.decide(0.10) == "approved"
    assert registry.decide(0.20) == "denied"
