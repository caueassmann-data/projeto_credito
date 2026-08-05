"""Shared FastAPI dependencies."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

from src.config import Settings
from src.model.registry import ModelRegistry


def get_registry(request: Request) -> ModelRegistry:
    """Return the ``ModelRegistry`` loaded once at app startup (see
    ``src.api.main``'s lifespan handler) -- never reloads the pickle
    files per-request."""
    return request.app.state.registry


_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(provided_key: str | None = Depends(_api_key_header)) -> None:
    """Reject the request with 401 unless ``X-API-Key`` matches the
    server's configured ``API_KEY``.

    When ``API_KEY`` is unset server-side (the default for local dev,
    tests, and CI), this is a no-op -- every request is allowed through,
    same as before this dependency existed. Settings is re-instantiated
    per call (not cached at import time) so tests can monkeypatch
    ``API_KEY`` and see the effect immediately, matching the pattern
    already used for ``OPENAI_API_KEY`` in ``src.llm.explain_llm``.
    """
    configured_key = Settings().api_key
    if configured_key is None:
        return
    if provided_key != configured_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")
