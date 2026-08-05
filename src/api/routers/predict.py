from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_registry
from src.api.schemas import CustomerInput, PredictResponse
from src.model.registry import DECISION_THRESHOLD, ModelRegistry

router = APIRouter()


@router.post("/predict", response_model=PredictResponse)
def predict(customer: CustomerInput, registry: ModelRegistry = Depends(get_registry)) -> PredictResponse:
    risk_score = registry.predict_risk(customer.model_dump())
    decision = registry.decide(risk_score)
    return PredictResponse(risk_score=risk_score, decision=decision, threshold_used=DECISION_THRESHOLD)
