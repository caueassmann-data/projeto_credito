"""Pydantic request/response schemas for the inference API.

``CustomerInput`` intentionally uses clean English field names and
``Literal`` categorical values -- good API ergonomics -- even though the
underlying model was trained on Portuguese column names with accented
one-hot categories (e.g. ``estado_civil_Viúvo``). The bridge between the
two lives in ``src.features.engineering.FIELD_NAME_MAP`` /
``MARITAL_STATUS_MAP`` / ``EDUCATION_MAP``, not here.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CustomerInput(BaseModel):
    age: int = Field(..., ge=18, le=120, description="Customer age in years")
    monthly_income: float = Field(..., ge=0, description="Declared monthly income")
    employment_months: int = Field(..., ge=0, description="Months at current job")
    dependents: int = Field(..., ge=0, description="Number of dependents")
    bureau_score: int = Field(..., ge=0, le=1000, description="External credit bureau score")
    negative_records_count: int = Field(..., ge=0, description="Count of negative bureau records")
    total_negative_amount: float = Field(..., ge=0, description="Total amount currently in default externally")
    cpf_inquiries_90d: int = Field(..., ge=0, description="Credit inquiries in the last 90 days")
    worst_delinquency_days: int = Field(..., ge=0, description="Worst historical late-payment streak, in days")
    internal_debt_balance: float = Field(..., ge=0, description="Outstanding balance on internal credit lines")
    relationship_days: int = Field(..., ge=0, description="Days since the customer's oldest account was opened")
    requested_amount: float = Field(..., gt=0, description="Amount requested for this application")
    term_months: int = Field(..., gt=0, description="Requested repayment term, in months")
    spending_90d: float = Field(..., ge=0, description="Total outgoing spend in the last 90 days")
    income_90d: float = Field(..., ge=0, description="Total incoming funds in the last 90 days")
    transactions_90d: int = Field(..., ge=0, description="Number of account transactions in the last 90 days")
    spending_30d: float = Field(..., ge=0, description="Total outgoing spend in the last 30 days")
    credit_limit_total: float = Field(..., ge=0, description="Sum of overdraft/credit limits across accounts")
    account_balance_total: float = Field(..., description="Sum of current balances across accounts")
    marital_status: Literal["single", "married", "divorced", "widowed"]
    education_level: Literal["elementary", "high_school", "higher_education", "postgraduate"]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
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
            ]
        }
    }


class PredictResponse(BaseModel):
    request_id: str = Field(..., description="Audit trail ID -- fetch via GET /audit/{request_id}")
    risk_score: float
    decision: Literal["approved", "denied"]
    threshold_used: float


class ExplanationFactor(BaseModel):
    feature_key: str
    description: str
    impact_score: float


class ExplainResponse(BaseModel):
    request_id: str = Field(..., description="Audit trail ID -- fetch via GET /audit/{request_id}")
    risk_score: float
    decision: Literal["approved", "denied"]
    top_factors: list[ExplanationFactor]


class ExplainNaturalResponse(BaseModel):
    request_id: str = Field(..., description="Audit trail ID -- fetch via GET /audit/{request_id}")
    risk_score: float
    decision: Literal["approved", "denied"]
    explanation_text: str
    source: Literal["llm", "stub"]
    citations: list[str] = []


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool


class AuditRecordResponse(BaseModel):
    """Full record of a past decision -- what a "right to explanation"
    request under LGPD Art. 20 would need to answer."""

    request_id: str
    timestamp: str
    endpoint: str
    input_payload: dict
    risk_score: float
    decision: Literal["approved", "denied"]
    threshold_used: float
    top_factors: list[ExplanationFactor] | None = None
    explanation_text: str | None = None
    explanation_source: Literal["llm", "stub"] | None = None
    citations: list[str] | None = None
    model_source: str | None = None
    model_version: str | None = None
