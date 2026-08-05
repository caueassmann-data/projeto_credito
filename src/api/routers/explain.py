from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_registry
from src.api.schemas import CustomerInput, ExplainResponse, ExplanationFactor
from src.explain.local_explainer import explain_customer
from src.model.registry import ModelRegistry

router = APIRouter()


@router.post("/explain", response_model=ExplainResponse)
def explain(customer: CustomerInput, registry: ModelRegistry = Depends(get_registry)) -> ExplainResponse:
    result = explain_customer(customer.model_dump(), registry)
    return ExplainResponse(
        risk_score=result.risk_score,
        decision=result.decision,
        top_factors=[
            ExplanationFactor(
                feature_key=factor.feature_key,
                description=factor.description,
                impact_score=factor.impact_score,
            )
            for factor in result.top_factors
        ],
    )
