from __future__ import annotations

from sqlalchemy import create_engine

from src.audit.logger import get_decision, log_decision


def _memory_engine():
    return create_engine("sqlite:///:memory:")


def test_log_and_retrieve_a_predict_decision(sample_customer_payload):
    engine = _memory_engine()
    request_id = log_decision(
        endpoint="predict",
        customer=sample_customer_payload,
        risk_score=0.42,
        decision="denied",
        threshold_used=0.15,
        model_source="pkl",
        model_version="unversioned",
        engine=engine,
    )

    record = get_decision(request_id, engine=engine)
    assert record is not None
    assert record["endpoint"] == "predict"
    assert record["risk_score"] == 0.42
    assert record["decision"] == "denied"
    assert record["input_payload"] == sample_customer_payload
    assert record["top_factors"] is None
    assert record["model_source"] == "pkl"


def test_log_and_retrieve_an_explain_natural_decision(sample_customer_payload):
    engine = _memory_engine()
    request_id = log_decision(
        endpoint="explain-natural",
        customer=sample_customer_payload,
        risk_score=0.42,
        decision="denied",
        threshold_used=0.15,
        top_factors=[{"feature_key": "score_bureau", "description": "Score", "impact_score": 0.5}],
        explanation_text="Sua solicitação foi negada.",
        explanation_source="stub",
        citations=["lgpd_direito_revisao.md"],
        engine=engine,
    )

    record = get_decision(request_id, engine=engine)
    assert record is not None
    assert record["top_factors"] == [{"feature_key": "score_bureau", "description": "Score", "impact_score": 0.5}]
    assert record["explanation_text"] == "Sua solicitação foi negada."
    assert record["citations"] == ["lgpd_direito_revisao.md"]


def test_unknown_request_id_returns_none():
    engine = _memory_engine()
    assert get_decision("does-not-exist", engine=engine) is None


def test_each_call_gets_a_unique_request_id(sample_customer_payload):
    engine = _memory_engine()
    id_a = log_decision(
        endpoint="predict", customer=sample_customer_payload, risk_score=0.1,
        decision="approved", threshold_used=0.15, engine=engine,
    )
    id_b = log_decision(
        endpoint="predict", customer=sample_customer_payload, risk_score=0.1,
        decision="approved", threshold_used=0.15, engine=engine,
    )
    assert id_a != id_b
