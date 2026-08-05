from __future__ import annotations


def test_predict_valid_payload_returns_200(api_client, sample_customer_payload):
    response = api_client.post("/predict", json=sample_customer_payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["decision"] in ("approved", "denied")
    assert body["threshold_used"] == 0.15


def test_predict_missing_required_field_returns_422(api_client, sample_customer_payload):
    # transactions_90d used to be silently defaulted to 0 by the old CLI
    # script -- the API must reject a request that omits it instead.
    incomplete = dict(sample_customer_payload)
    del incomplete["transactions_90d"]
    response = api_client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_predict_invalid_marital_status_returns_422(api_client, sample_customer_payload):
    payload = dict(sample_customer_payload, marital_status="unknown")
    response = api_client.post("/predict", json=payload)
    assert response.status_code == 422
