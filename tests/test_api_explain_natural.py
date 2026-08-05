from __future__ import annotations

import os

import pytest

# Captured at collection time, before the autouse `no_openai_key` fixture
# wipes OPENAI_API_KEY from the environment for every test.
_REAL_OPENAI_KEY = os.getenv("OPENAI_API_KEY")


def test_explain_natural_defaults_to_stub_without_api_key(api_client, sample_customer_payload):
    response = api_client.post("/explain-natural", json=sample_customer_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "stub"
    assert body["explanation_text"]
    assert body["decision"] in ("approved", "denied")


@pytest.mark.skipif(not _REAL_OPENAI_KEY, reason="requires a real OPENAI_API_KEY; skipped in CI")
def test_explain_natural_uses_live_llm_when_key_present(api_client, sample_customer_payload, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", _REAL_OPENAI_KEY)
    response = api_client.post("/explain-natural", json=sample_customer_payload)
    assert response.status_code == 200
    assert response.json()["source"] == "llm"
