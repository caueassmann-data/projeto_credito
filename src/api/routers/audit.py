from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.schemas import AuditRecordResponse, ExplanationFactor
from src.audit.logger import get_decision

router = APIRouter()


@router.get("/audit/{request_id}", response_model=AuditRecordResponse)
def get_audit_record(request_id: str) -> AuditRecordResponse:
    """Retrieve a previously logged decision -- the concrete mechanism a
    customer's "right to explanation" (LGPD Art. 20) request would use."""
    record = get_decision(request_id)
    if record is None:
        raise HTTPException(status_code=404, detail="No audit record found for this request_id")

    top_factors = (
        [ExplanationFactor(**factor) for factor in record["top_factors"]]
        if record["top_factors"] is not None
        else None
    )
    return AuditRecordResponse(
        request_id=record["request_id"],
        timestamp=record["timestamp"],
        endpoint=record["endpoint"],
        input_payload=record["input_payload"],
        risk_score=record["risk_score"],
        decision=record["decision"],
        threshold_used=record["threshold_used"],
        top_factors=top_factors,
        explanation_text=record["explanation_text"],
        explanation_source=record["explanation_source"],
        citations=record["citations"],
        model_source=record["model_source"],
        model_version=record["model_version"],
    )
