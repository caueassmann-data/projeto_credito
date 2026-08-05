from __future__ import annotations


def test_explain_returns_top_factors(api_client, sample_customer_payload):
    response = api_client.post("/explain", json=sample_customer_payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["decision"] in ("approved", "denied")
    assert 1 <= len(body["top_factors"]) <= 3
    for factor in body["top_factors"]:
        assert factor["feature_key"]
        assert factor["description"]
