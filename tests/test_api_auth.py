from __future__ import annotations


def test_predict_open_when_no_api_key_configured(api_client, sample_customer_payload):
    # Default (local dev / tests / CI): no API_KEY set server-side -> no
    # auth required, same behavior as before this dependency existed.
    response = api_client.post("/predict", json=sample_customer_payload)
    assert response.status_code == 200


def test_health_never_requires_a_key(api_client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret123")
    response = api_client.get("/health")
    assert response.status_code == 200


def test_predict_rejects_missing_key_when_configured(api_client, sample_customer_payload, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret123")
    response = api_client.post("/predict", json=sample_customer_payload)
    assert response.status_code == 401


def test_predict_rejects_wrong_key(api_client, sample_customer_payload, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret123")
    response = api_client.post(
        "/predict", json=sample_customer_payload, headers={"X-API-Key": "wrong-key"}
    )
    assert response.status_code == 401


def test_predict_accepts_correct_key(api_client, sample_customer_payload, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret123")
    response = api_client.post(
        "/predict", json=sample_customer_payload, headers={"X-API-Key": "secret123"}
    )
    assert response.status_code == 200


def test_audit_endpoint_requires_key_when_configured(api_client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret123")
    response = api_client.get("/audit/does-not-exist")
    assert response.status_code == 401
