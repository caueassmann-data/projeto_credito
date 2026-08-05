"""FastAPI application entry point.

Run locally with:

    uvicorn src.api.main:app --reload

Interactive docs are available at ``/docs`` (Swagger) and ``/redoc``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routers import audit, explain, health, predict
from src.model.registry import ModelRegistry


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Load the model once at startup rather than on every request.
    app.state.registry = ModelRegistry.load()
    yield


app = FastAPI(
    title="Credit Risk Inference API",
    description=(
        "Serves the trained credit-risk model: risk scoring, local "
        "explainability, and (see /explain-natural) LLM-generated "
        "customer-facing explanations."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health.router, tags=["health"])
app.include_router(predict.router, tags=["predict"])
app.include_router(explain.router, tags=["explain"])
app.include_router(audit.router, tags=["audit"])
