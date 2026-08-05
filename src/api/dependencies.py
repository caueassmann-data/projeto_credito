"""Shared FastAPI dependencies."""

from __future__ import annotations

from fastapi import Request

from src.model.registry import ModelRegistry


def get_registry(request: Request) -> ModelRegistry:
    """Return the ``ModelRegistry`` loaded once at app startup (see
    ``src.api.main``'s lifespan handler) -- never reloads the pickle
    files per-request."""
    return request.app.state.registry
