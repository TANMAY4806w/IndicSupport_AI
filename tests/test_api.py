"""Tests for the FastAPI POST /classify and GET /health endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from indicsupport.api import create_app
from indicsupport.config import INTENT_LABELS, URGENCY_LABELS


def test_health_and_multilingual_classify() -> None:
    app = create_app()
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health_data = health_res.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True

        samples = [
            "Mera ₹499 UPI se kat gaya par order confirm nahi hua, urgent!",
            "ऐप लॉगिन करते ही क्रैश हो रहा है, कृपया तुरंत ठीक करें।",
            "माझी ऑर्डर #ORD-4821 अजून आली नाही, खूप उशीर झाला आहे.",
        ]
        for text in samples:
            res = client.post("/classify", json={"text": text})
            assert res.status_code == 200
            data = res.json()
            assert data["intent"] in INTENT_LABELS
            assert data["urgency"] in URGENCY_LABELS
            assert 0.0 <= data["confidence"] <= 1.0
            assert data["route_decision"] in ("auto_route", "human_review")
            assert data["latency_ms"] >= 0.0


def test_classify_rejects_empty_text() -> None:
    app = create_app()
    with TestClient(app) as client:
        res = client.post("/classify", json={"text": "   "})
        assert res.status_code == 422
