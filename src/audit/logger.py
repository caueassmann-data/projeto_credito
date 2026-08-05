"""Audit trail for every risk-scoring / explanation decision.

LGPD Article 20 gives a credit applicant the right to request review of
an automated decision, and the right to a clear explanation of the
criteria used. Answering that request requires being able to reconstruct
-- after the fact -- exactly what happened for a given decision: which
inputs went in, which factors and score came out, and (when the LLM
explainer was used) exactly what text was shown to the customer and
which model produced it.

Without this module, the API answers a request and forgets it. This
persists every decision to a SQLite table (via the same DB_BACKEND
abstraction as the rest of the project) so ``GET /audit/{request_id}``
can answer "what did the model decide, and why" days or months later --
the actual mechanism a "right to explanation" request would use.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.db import get_engine

AUDIT_TABLE = "audit_log"

_CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {AUDIT_TABLE} (
    request_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    input_payload TEXT NOT NULL,
    risk_score REAL NOT NULL,
    decision TEXT NOT NULL,
    threshold_used REAL NOT NULL,
    top_factors TEXT,
    explanation_text TEXT,
    explanation_source TEXT,
    citations TEXT,
    model_source TEXT,
    model_version TEXT
)
"""


def _ensure_table(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text(_CREATE_TABLE_SQL))


def log_decision(
    endpoint: str,
    customer: dict,
    risk_score: float,
    decision: str,
    threshold_used: float,
    top_factors: list[dict] | None = None,
    explanation_text: str | None = None,
    explanation_source: str | None = None,
    citations: list[str] | None = None,
    model_source: str | None = None,
    model_version: str | None = None,
    engine: Engine | None = None,
) -> str:
    """Persist one decision and return its ``request_id``."""
    if engine is None:
        engine = get_engine()
    _ensure_table(engine)

    request_id = str(uuid.uuid4())
    with engine.begin() as conn:
        conn.execute(
            text(
                f"""
                INSERT INTO {AUDIT_TABLE}
                (request_id, timestamp, endpoint, input_payload, risk_score, decision,
                 threshold_used, top_factors, explanation_text, explanation_source,
                 citations, model_source, model_version)
                VALUES (:request_id, :timestamp, :endpoint, :input_payload, :risk_score, :decision,
                        :threshold_used, :top_factors, :explanation_text, :explanation_source,
                        :citations, :model_source, :model_version)
                """
            ),
            {
                "request_id": request_id,
                "timestamp": datetime.now(UTC).isoformat(),
                "endpoint": endpoint,
                "input_payload": json.dumps(customer),
                "risk_score": risk_score,
                "decision": decision,
                "threshold_used": threshold_used,
                "top_factors": json.dumps(top_factors) if top_factors is not None else None,
                "explanation_text": explanation_text,
                "explanation_source": explanation_source,
                "citations": json.dumps(citations) if citations is not None else None,
                "model_source": model_source,
                "model_version": model_version,
            },
        )
    return request_id


def get_decision(request_id: str, engine: Engine | None = None) -> dict[str, Any] | None:
    """Retrieve a previously logged decision by its ``request_id``, or ``None``."""
    if engine is None:
        engine = get_engine()
    _ensure_table(engine)

    with engine.begin() as conn:
        row = conn.execute(
            text(f"SELECT * FROM {AUDIT_TABLE} WHERE request_id = :request_id"),
            {"request_id": request_id},
        ).mappings().first()

    if row is None:
        return None

    record = dict(row)
    record["input_payload"] = json.loads(record["input_payload"])
    record["top_factors"] = json.loads(record["top_factors"]) if record["top_factors"] else None
    record["citations"] = json.loads(record["citations"]) if record["citations"] else None
    return record
