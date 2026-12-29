"""Pydantic v2 request and response schemas for the IndicSupport AI API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    """Input payload for POST /classify."""

    text: str = Field(
        ...,
        min_length=2,
        max_length=2000,
        description="Customer support ticket text in Hindi, Marathi, or Hinglish.",
        examples=["Mera ₹499 UPI se kat gaya par order confirm nahi hua, urgent!"],
    )


class ClassifyResponse(BaseModel):
    """Structured classification and routing output."""

    intent: str = Field(..., description="Predicted ticket intent (billing, technical, complaint, general).")
    urgency: str = Field(..., description="Predicted urgency level (low, medium, high).")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Joint min confidence across intent and urgency.")
    intent_confidence: float = Field(..., ge=0.0, le=1.0)
    urgency_confidence: float = Field(..., ge=0.0, le=1.0)
    route_decision: str = Field(..., description="'auto_route' when confidence >= threshold, else 'human_review'.")
    model_backend: str = Field(..., description="Active inference backend (onnx_int8, onnx_fp32, or tfidf_logreg).")
    latency_ms: float = Field(..., ge=0.0, description="End-to-end inference latency in milliseconds.")


class HealthResponse(BaseModel):
    """Health check payload for GET /health."""

    status: str
    model_backend: str
    model_loaded: bool
