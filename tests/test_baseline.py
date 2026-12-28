"""Tests for Phase 1 TF-IDF baseline training and inference."""

from __future__ import annotations

from pathlib import Path

from indicsupport.config import INTENT_LABELS, URGENCY_LABELS, Phase1Config
from indicsupport.data import generate_tickets, stratified_split
from indicsupport.models import train_and_log_baseline


def test_baseline_training_and_single_prediction(tmp_path: Path) -> None:
    df = generate_tickets(total_samples=1500, seed=42)
    train_df, val_df, test_df = stratified_split(df, 0.70, 0.15, 0.15, seed=42)

    cfg = Phase1Config(
        seed=42,
        total_samples=1500,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        output_dir=tmp_path / "data",
        language_weights={"hinglish": 0.40, "hi": 0.35, "mr": 0.25},
        tfidf={
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5],
            "max_word_features": 5000,
            "max_char_features": 8000,
            "min_df": 2,
            "sublinear_tf": True,
        },
        models=[
            {"name": "tfidf_logreg", "classifier": "logreg", "C": 2.0, "max_iter": 500, "class_weight": "balanced"}
        ],
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        mlflow_experiment_name="test-phase1",
        artifacts_dir=tmp_path / "artifacts",
    )

    results = train_and_log_baseline(cfg, train_df, val_df, test_df)
    assert len(results) == 1
    metrics = results[0]["metrics"]
    assert metrics["test_intent_macro_f1"] > 0.80
    assert metrics["test_urgency_macro_f1"] > 0.75
    assert Path(results[0]["model_path"]).exists()

    import joblib

    model = joblib.load(results[0]["model_path"])
    pred = model.predict_one("Mera ₹499 UPI se kat gaya par order confirm nahi hua, urgent!")
    assert pred["intent"] in INTENT_LABELS
    assert pred["urgency"] in URGENCY_LABELS
    assert 0.0 <= pred["confidence"] <= 1.0
    assert pred["latency_ms"] >= 0.0
