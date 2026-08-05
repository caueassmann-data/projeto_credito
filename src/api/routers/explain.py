from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_registry
from src.api.schemas import (
    CustomerInput,
    ExplainNaturalResponse,
    ExplainResponse,
    ExplanationFactor,
)
from src.audit.logger import log_decision
from src.explain.local_explainer import explain_customer
from src.llm.explain_llm import generate_natural_explanation
from src.model.registry import DECISION_THRESHOLD, ModelRegistry

router = APIRouter()


@router.post("/explain", response_model=ExplainResponse)
def explain(customer: CustomerInput, registry: ModelRegistry = Depends(get_registry)) -> ExplainResponse:
    result = explain_customer(customer.model_dump(), registry)
    top_factors = [
        {"feature_key": factor.feature_key, "description": factor.description, "impact_score": factor.impact_score}
        for factor in result.top_factors
    ]
    request_id = log_decision(
        endpoint="explain",
        customer=customer.model_dump(),
        risk_score=result.risk_score,
        decision=result.decision,
        threshold_used=DECISION_THRESHOLD,
        top_factors=top_factors,
        model_source=registry.source,
        model_version=registry.version,
    )
    return ExplainResponse(
        request_id=request_id,
        risk_score=result.risk_score,
        decision=result.decision,
        top_factors=[ExplanationFactor(**factor) for factor in top_factors],
    )


@router.post("/explain-natural", response_model=ExplainNaturalResponse)
def explain_natural(
    customer: CustomerInput, registry: ModelRegistry = Depends(get_registry)
) -> ExplainNaturalResponse:
    local_explanation = explain_customer(customer.model_dump(), registry)
    natural = generate_natural_explanation(local_explanation)
    top_factors = [
        {"feature_key": factor.feature_key, "description": factor.description, "impact_score": factor.impact_score}
        for factor in local_explanation.top_factors
    ]
    request_id = log_decision(
        endpoint="explain-natural",
        customer=customer.model_dump(),
        risk_score=natural.risk_score,
        decision=natural.decision,
        threshold_used=DECISION_THRESHOLD,
        top_factors=top_factors,
        explanation_text=natural.explanation_text,
        explanation_source=natural.source,
        citations=natural.citations,
        model_source=registry.source,
        model_version=registry.version,
    )
    return ExplainNaturalResponse(
        request_id=request_id,
        risk_score=natural.risk_score,
        decision=natural.decision,
        explanation_text=natural.explanation_text,
        source=natural.source,
        citations=natural.citations,
    )
