"""Scikit-Learn TF-IDF + Classical Classifier baseline with MLflow tracking."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from indicsupport.config import INTENT_LABELS, LANGUAGE_LABELS, URGENCY_LABELS, Phase1Config


def _build_vectorizer(tfidf_cfg: dict[str, Any]) -> FeatureUnion:
    """Build a word + char_wb TF-IDF FeatureUnion suitable for Devanagari and Hinglish."""
    word_vec = TfidfVectorizer(
        ngram_range=tuple(tfidf_cfg["word_ngram_range"]),
        max_features=int(tfidf_cfg["max_word_features"]),
        min_df=int(tfidf_cfg["min_df"]),
        sublinear_tf=bool(tfidf_cfg["sublinear_tf"]),
        token_pattern=r"(?u)\b\w+\b",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=tuple(tfidf_cfg["char_ngram_range"]),
        max_features=int(tfidf_cfg["max_char_features"]),
        min_df=int(tfidf_cfg["min_df"]),
        sublinear_tf=bool(tfidf_cfg["sublinear_tf"]),
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def _build_classifier(model_cfg: dict[str, Any], seed: int) -> Any:
    clf_type = model_cfg["classifier"].lower()
    if clf_type == "logreg":
        return LogisticRegression(
            C=float(model_cfg.get("C", 1.0)),
            max_iter=int(model_cfg.get("max_iter", 1000)),
            class_weight=model_cfg.get("class_weight", "balanced"),
            random_state=seed,
        )
    if clf_type == "linearsvc":
        base_svc = LinearSVC(
            C=float(model_cfg.get("C", 1.0)),
            max_iter=int(model_cfg.get("max_iter", 2000)),
            class_weight=model_cfg.get("class_weight", "balanced"),
            random_state=seed,
        )
        return CalibratedClassifierCV(base_svc, cv=3, method="sigmoid")
    raise ValueError(f"Unsupported classifier type: {clf_type}")


@dataclass
class DualTaskBaseline:
    """Wrapper holding separate TF-IDF pipelines for intent and urgency."""

    model_name: str
    intent_pipeline: Pipeline
    urgency_pipeline: Pipeline

    def predict(self, texts: list[str] | pd.Series) -> dict[str, Any]:
        """Predict intent, urgency, and joint confidence for a batch of texts."""
        intent_probs = self.intent_pipeline.predict_proba(texts)
        urgency_probs = self.urgency_pipeline.predict_proba(texts)

        intent_classes = self.intent_pipeline.classes_
        urgency_classes = self.urgency_pipeline.classes_

        intent_idx = np.argmax(intent_probs, axis=1)
        urgency_idx = np.argmax(urgency_probs, axis=1)

        intents = [str(intent_classes[i]) for i in intent_idx]
        urgencies = [str(urgency_classes[i]) for i in urgency_idx]
        intent_conf = [float(intent_probs[row, i]) for row, i in enumerate(intent_idx)]
        urgency_conf = [float(urgency_probs[row, i]) for row, i in enumerate(urgency_idx)]
        joint_conf = [round(min(ic, uc), 4) for ic, uc in zip(intent_conf, urgency_conf)]

        return {
            "intent": intents,
            "urgency": urgencies,
            "intent_confidence": intent_conf,
            "urgency_confidence": urgency_conf,
            "confidence": joint_conf,
        }

    def predict_one(self, text: str) -> dict[str, Any]:
        """Predict intent, urgency, confidence, and latency for a single ticket."""
        t0 = time.perf_counter()
        out = self.predict([text])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "intent": out["intent"][0],
            "urgency": out["urgency"][0],
            "confidence": out["confidence"][0],
            "latency_ms": round(latency_ms, 3),
        }


def evaluate_predictions(
    y_true: pd.Series | list[str],
    y_pred: list[str],
    labels: tuple[str, ...],
    languages: pd.Series | None = None,
    prefix: str = "",
) -> dict[str, float]:
    """Compute accuracy, macro/weighted F1, per-class F1, and per-language macro F1."""
    metrics: dict[str, float] = {
        f"{prefix}accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}macro_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        f"{prefix}weighted_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="weighted", zero_division=0)),
    }

    report = classification_report(
        y_true,
        y_pred,
        labels=list(labels),
        output_dict=True,
        zero_division=0,
    )
    for lbl in labels:
        metrics[f"{prefix}f1_{lbl}"] = float(report[lbl]["f1-score"])

    if languages is not None:
        y_true_arr = np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred)
        lang_arr = np.asarray(languages)
        for lang in LANGUAGE_LABELS:
            mask = lang_arr == lang
            if mask.any():
                metrics[f"{prefix}macro_f1_{lang}"] = float(
                    f1_score(y_true_arr[mask], y_pred_arr[mask], average="macro", zero_division=0)
                )

    return metrics


def benchmark_single_inference(model: DualTaskBaseline, texts: list[str], limit: int = 200) -> dict[str, float]:
    """Measure single-ticket inference latency (ms) on CPU."""
    sample = texts[:limit]
    latencies: list[float] = []
    # Warm-up
    if sample:
        model.predict_one(sample[0])
    for txt in sample:
        res = model.predict_one(txt)
        latencies.append(res["latency_ms"])
    arr = np.asarray(latencies, dtype=float)
    return {
        "latency_mean_ms": float(np.mean(arr)),
        "latency_p50_ms": float(np.percentile(arr, 50)),
        "latency_p95_ms": float(np.percentile(arr, 95)),
    }


def train_and_log_baseline(
    cfg: Phase1Config,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Train all configured Phase 1 TF-IDF baselines and log runs to MLflow."""
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    mlflow_db_path = Path(cfg.mlflow_tracking_uri.replace("sqlite:///", ""))
    if not mlflow_db_path.is_absolute():
        mlflow_db_path = cfg.artifacts_dir.parents[1] / mlflow_db_path
    mlflow_db_path.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path.as_posix()}")
    mlflow.set_experiment(cfg.mlflow_experiment_name)

    results: list[dict[str, Any]] = []

    for model_cfg in cfg.models:
        model_name = str(model_cfg["name"])
        intent_pipe = Pipeline(
            [
                ("features", _build_vectorizer(cfg.tfidf)),
                ("clf", _build_classifier(model_cfg, cfg.seed)),
            ]
        )
        urgency_pipe = Pipeline(
            [
                ("features", _build_vectorizer(cfg.tfidf)),
                ("clf", _build_classifier(model_cfg, cfg.seed)),
            ]
        )

        intent_pipe.fit(train_df["text"], train_df["intent"])
        urgency_pipe.fit(train_df["text"], train_df["urgency"])

        baseline = DualTaskBaseline(
            model_name=model_name,
            intent_pipeline=intent_pipe,
            urgency_pipeline=urgency_pipe,
        )

        val_preds = baseline.predict(val_df["text"])
        test_preds = baseline.predict(test_df["text"])

        metrics: dict[str, float] = {}
        metrics.update(
            evaluate_predictions(
                val_df["intent"],
                val_preds["intent"],
                INTENT_LABELS,
                languages=val_df["language"],
                prefix="val_intent_",
            )
        )
        metrics.update(
            evaluate_predictions(
                val_df["urgency"],
                val_preds["urgency"],
                URGENCY_LABELS,
                languages=val_df["language"],
                prefix="val_urgency_",
            )
        )
        metrics.update(
            evaluate_predictions(
                test_df["intent"],
                test_preds["intent"],
                INTENT_LABELS,
                languages=test_df["language"],
                prefix="test_intent_",
            )
        )
        metrics.update(
            evaluate_predictions(
                test_df["urgency"],
                test_preds["urgency"],
                URGENCY_LABELS,
                languages=test_df["language"],
                prefix="test_urgency_",
            )
        )
        metrics.update(benchmark_single_inference(baseline, test_df["text"].tolist()))

        model_dir = cfg.artifacts_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "baseline_model.joblib"
        metrics_path = model_dir / "metrics.json"
        cm_intent_path = model_dir / "confusion_matrix_intent.csv"
        cm_urgency_path = model_dir / "confusion_matrix_urgency.csv"
        errors_path = model_dir / "error_analysis.csv"

        cm_intent = pd.DataFrame(
            confusion_matrix(test_df["intent"], test_preds["intent"], labels=list(INTENT_LABELS)),
            index=[f"true_{l}" for l in INTENT_LABELS],
            columns=[f"pred_{l}" for l in INTENT_LABELS],
        )
        cm_urgency = pd.DataFrame(
            confusion_matrix(test_df["urgency"], test_preds["urgency"], labels=list(URGENCY_LABELS)),
            index=[f"true_{l}" for l in URGENCY_LABELS],
            columns=[f"pred_{l}" for l in URGENCY_LABELS],
        )
        cm_intent.to_csv(cm_intent_path, encoding="utf-8")
        cm_urgency.to_csv(cm_urgency_path, encoding="utf-8")

        error_df = test_df[["ticket_id", "language", "source", "text", "intent", "urgency"]].copy()
        error_df = error_df.rename(columns={"intent": "true_intent", "urgency": "true_urgency"})
        error_df["pred_intent"] = test_preds["intent"]
        error_df["pred_urgency"] = test_preds["urgency"]
        error_df["confidence"] = test_preds["confidence"]
        misclassified = error_df[
            (error_df["true_intent"] != error_df["pred_intent"])
            | (error_df["true_urgency"] != error_df["pred_urgency"])
        ]
        misclassified.to_csv(errors_path, index=False, encoding="utf-8")

        joblib.dump(baseline, model_path)
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        with mlflow.start_run(run_name=model_name) as run:
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "classifier": model_cfg["classifier"],
                    "C": model_cfg.get("C", 1.0),
                    "word_ngram_range": str(cfg.tfidf["word_ngram_range"]),
                    "char_ngram_range": str(cfg.tfidf["char_ngram_range"]),
                    "max_word_features": cfg.tfidf["max_word_features"],
                    "max_char_features": cfg.tfidf["max_char_features"],
                    "train_rows": len(train_df),
                    "val_rows": len(val_df),
                    "test_rows": len(test_df),
                    "seed": cfg.seed,
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(metrics_path))
            mlflow.log_artifact(str(cm_intent_path))
            mlflow.log_artifact(str(cm_urgency_path))
            mlflow.log_artifact(str(errors_path))
            run_id = run.info.run_id

        results.append(
            {
                "model_name": model_name,
                "mlflow_run_id": run_id,
                "model_path": str(model_path),
                "metrics": metrics,
            }
        )

    summary_path = cfg.artifacts_dir / "baseline_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results
