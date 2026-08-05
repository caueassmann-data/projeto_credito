from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_registry
from src.api.schemas import CustomerInput, PredictResponse
from src.audit.logger import log_decision
from src.model.registry import DECISION_THRESHOLD, ModelRegistry

router = APIRouter()


@router.post("/predict", response_model=PredictResponse)
def predict(customer: CustomerInput, registry: ModelRegistry = Depends(get_registry)) -> PredictResponse:
    risk_score = registry.predict_risk(customer.model_dump())
    decision = registry.decide(risk_score)
    request_id = log_decision(
        endpoint="predict",
        customer=customer.model_dump(),
        risk_score=risk_score,
        decision=decision,
        threshold_used=DECISION_THRESHOLD,
        model_source=registry.source,
        model_version=registry.version,
    )
    return PredictResponse(
        request_id=request_id, risk_score=risk_score, decision=decision, threshold_used=DECISION_THRESHOLD
    )
