"""Configuration and shared label definitions for IndicSupport AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

INTENT_LABELS: tuple[str, ...] = ("billing", "technical", "complaint", "general")
URGENCY_LABELS: tuple[str, ...] = ("low", "medium", "high")
LANGUAGE_LABELS: tuple[str, ...] = ("hi", "mr", "hinglish")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Phase1Config:
    """Typed configuration for Phase 1 dataset generation and baseline training."""

    seed: int
    total_samples: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    output_dir: Path
    language_weights: dict[str, float]
    tfidf: dict[str, Any]
    models: list[dict[str, Any]]
    mlflow_tracking_uri: str
    mlflow_experiment_name: str
    artifacts_dir: Path


def load_phase1_config(config_path: str | Path | None = None) -> Phase1Config:
    """Load Phase 1 YAML configuration, resolving relative paths against project root."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "phase1.yaml"
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    ds = raw["dataset"]
    mlf = raw["mlflow"]

    output_dir = Path(ds["output_dir"])
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    artifacts_dir = Path(raw["artifacts_dir"])
    if not artifacts_dir.is_absolute():
        artifacts_dir = PROJECT_ROOT / artifacts_dir

    return Phase1Config(
        seed=int(raw["seed"]),
        total_samples=int(ds["total_samples"]),
        train_ratio=float(ds["train_ratio"]),
        val_ratio=float(ds["val_ratio"]),
        test_ratio=float(ds["test_ratio"]),
        output_dir=output_dir,
        language_weights=dict(ds["language_weights"]),
        tfidf=dict(raw["tfidf"]),
        models=list(raw["models"]),
        mlflow_tracking_uri=str(mlf["tracking_uri"]),
        mlflow_experiment_name=str(mlf["experiment_name"]),
        artifacts_dir=artifacts_dir,
    )
