"""FastAPI inference service for IndicSupport AI (ONNX Runtime + TF-IDF fallback)."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from transformers import AutoTokenizer

from indicsupport.config import PROJECT_ROOT
from indicsupport.models.encoder import ID_TO_INTENT, ID_TO_URGENCY

from .schemas import ClassifyRequest, ClassifyResponse, HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("indicsupport.api")

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.80"))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


class InferenceEngine:
    """Loads ONNX Runtime encoder (preferred) or TF-IDF baseline fallback."""

    def __init__(self) -> None:
        self.backend: str = "uninitialized"
        self.session: ort.InferenceSession | None = None
        self.tokenizer: Any = None
        self.baseline: Any = None
        self.max_length: int = 128

    def load(self) -> None:
        onnx_int8 = Path(
            os.getenv(
                "ONNX_MODEL_PATH",
                str(PROJECT_ROOT / "artifacts" / "phase3_onnx" / "indicsupport_encoder_int8.onnx"),
            )
        )
        onnx_fp32 = PROJECT_ROOT / "artifacts" / "phase3_onnx" / "indicsupport_encoder.onnx"
        tok_dir = Path(
            os.getenv(
                "TOKENIZER_DIR",
                str(PROJECT_ROOT / "artifacts" / "phase2_encoder" / "tokenizer"),
            )
        )
        tfidf_path = PROJECT_ROOT / "artifacts" / "phase1_baseline" / "tfidf_logreg" / "baseline_model.joblib"

        selected_onnx: Path | None = None
        if onnx_int8.exists() and tok_dir.exists():
            selected_onnx = onnx_int8
            self.backend = "onnx_int8"
        elif onnx_fp32.exists() and tok_dir.exists():
            selected_onnx = onnx_fp32
            self.backend = "onnx_fp32"

        if selected_onnx is not None:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", "4"))
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(str(selected_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
            self.tokenizer = AutoTokenizer.from_pretrained(tok_dir)
            logger.info("Loaded ONNX backend '%s' from %s", self.backend, selected_onnx)
            return

        if tfidf_path.exists():
            self.baseline = joblib.load(tfidf_path)
            self.backend = "tfidf_logreg"
            logger.info("ONNX artifacts not found; loaded TF-IDF fallback from %s", tfidf_path)
            return

        raise RuntimeError("No trained ONNX or TF-IDF model artifacts found.")

    def predict(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()

        if self.session is not None and self.tokenizer is not None:
            enc = self.tokenizer(text, truncation=True, max_length=self.max_length, return_tensors="np")
            i_logits, u_logits = self.session.run(
                None,
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )
            i_probs = _softmax(i_logits)[0]
            u_probs = _softmax(u_logits)[0]

            i_idx = int(np.argmax(i_probs))
            u_idx = int(np.argmax(u_probs))
            i_conf = round(float(i_probs[i_idx]), 4)
            u_conf = round(float(u_probs[u_idx]), 4)
            intent = ID_TO_INTENT[i_idx]
            urgency = ID_TO_URGENCY[u_idx]
        elif self.baseline is not None:
            out = self.baseline.predict([text])
            intent = out["intent"][0]
            urgency = out["urgency"][0]
            i_conf = round(float(out["intent_confidence"][0]), 4)
            u_conf = round(float(out["urgency_confidence"][0]), 4)
        else:
            raise RuntimeError("Inference engine is not initialized.")

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        confidence = round(min(i_conf, u_conf), 4)
        route_decision = "auto_route" if confidence >= CONFIDENCE_THRESHOLD else "human_review"

        return {
            "intent": intent,
            "urgency": urgency,
            "confidence": confidence,
            "intent_confidence": i_conf,
            "urgency_confidence": u_conf,
            "route_decision": route_decision,
            "model_backend": self.backend,
            "latency_ms": latency_ms,
        }


def create_app() -> FastAPI:
    engine = InferenceEngine()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        engine.load()
        yield

    application = FastAPI(
        title="IndicSupport AI",
        description="Multilingual (Hindi / Marathi / Hinglish) Customer Support Ticket Classifier",
        version="0.3.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        loaded = engine.session is not None or engine.baseline is not None
        return HealthResponse(
            status="ok" if loaded else "degraded",
            model_backend=engine.backend,
            model_loaded=loaded,
        )

    @application.post("/classify", response_model=ClassifyResponse)
    def classify(payload: ClassifyRequest) -> ClassifyResponse:
        text = payload.text.strip()
        if len(text) < 2:
            raise HTTPException(status_code=422, detail="Ticket text must contain at least 2 non-whitespace characters.")

        result = engine.predict(text)
        logger.info(
            "POST /classify | backend=%s | intent=%s (%.2f) | urgency=%s (%.2f) | route=%s | latency_ms=%.2f",
            result["model_backend"],
            result["intent"],
            result["intent_confidence"],
            result["urgency"],
            result["urgency_confidence"],
            result["route_decision"],
            result["latency_ms"],
        )
        return ClassifyResponse(**result)

    return application


app = create_app()
