from __future__ import annotations


def test_predict_response_includes_request_id_and_is_auditable(api_client, sample_customer_payload):
    predict_response = api_client.post("/predict", json=sample_customer_payload)
    request_id = predict_response.json()["request_id"]
    assert request_id

    audit_response = api_client.get(f"/audit/{request_id}")
    assert audit_response.status_code == 200
    record = audit_response.json()
    assert record["endpoint"] == "predict"
    assert record["risk_score"] == predict_response.json()["risk_score"]
    assert record["decision"] == predict_response.json()["decision"]
    assert record["input_payload"] == sample_customer_payload


def test_explain_natural_audit_record_includes_explanation_text(api_client, sample_customer_payload):
    response = api_client.post("/explain-natural", json=sample_customer_payload)
    request_id = response.json()["request_id"]

    record = api_client.get(f"/audit/{request_id}").json()
    assert record["explanation_text"] == response.json()["explanation_text"]
    assert record["explanation_source"] == "stub"
    assert record["top_factors"] is not None


def test_unknown_request_id_returns_404(api_client):
    response = api_client.get("/audit/does-not-exist")
    assert response.status_code == 404
