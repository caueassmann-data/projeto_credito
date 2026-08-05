from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_registry
from src.api.schemas import HealthResponse
from src.model.registry import ModelRegistry

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(registry: ModelRegistry = Depends(get_registry)) -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=registry.model is not None)
