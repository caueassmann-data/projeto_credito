from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def sample_customer_payload() -> dict:
    """A complete, valid customer dict covering every required field in
    ``src.features.engineering.REQUIRED_FIELDS`` -- mirrors the example
    customer used across the CLI scripts, but as the canonical English
    schema."""
    return {
        "age": 25,
        "monthly_income": 2500.0,
        "employment_months": 6,
        "dependents": 3,
        "bureau_score": 350,
        "negative_records_count": 2,
        "total_negative_amount": 1500.0,
        "cpf_inquiries_90d": 5,
        "worst_delinquency_days": 45,
        "internal_debt_balance": 1200.0,
        "relationship_days": 100,
        "requested_amount": 5000.0,
        "term_months": 12,
        "spending_90d": 1500.0,
        "income_90d": 2500.0,
        "transactions_90d": 10,
        "spending_30d": 800.0,
        "credit_limit_total": 2000.0,
        "account_balance_total": 9130.54,
        "marital_status": "single",
        "education_level": "high_school",
    }


@pytest.fixture
def api_client():
    """A TestClient with the app's lifespan (model loading) triggered."""
    with TestClient(app) as client:
        yield client


@pytest.fixture(autouse=True)
def no_openai_key(monkeypatch):
    """Ensure LLM-related tests default to the deterministic offline stub
    unless a test explicitly re-sets the key -- keeps the suite (and CI)
    free of network calls and secrets."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
