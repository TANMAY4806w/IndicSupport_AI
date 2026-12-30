"""Configuration and shared label definitions for IndicSupport AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

INTENT_LABELS: tuple[str, ...] = ("billing", "technical", "complaint", "general")
URGENCY_LABELS: tuple[str, ...] = ("low", "medium", "high")
LANGUAGE_LABELS: tuple[str, ...] = ("hi", "mr", "hinglish")

INTENT_TO_ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(INTENT_LABELS)}
ID_TO_INTENT: dict[int, str] = {idx: lbl for idx, lbl in enumerate(INTENT_LABELS)}
URGENCY_TO_ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(URGENCY_LABELS)}
ID_TO_URGENCY: dict[int, str] = {idx: lbl for idx, lbl in enumerate(URGENCY_LABELS)}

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


@dataclass(frozen=True)
class Phase2Config:
    """Typed configuration for Phase 2 encoder and LLM fine-tuning."""

    seed: int
    data_dir: Path
    encoder: dict[str, Any]
    llm: dict[str, Any]
    mlflow_tracking_uri: str
    mlflow_experiment_name: str


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_phase2_config(config_path: str | Path | None = None) -> Phase2Config:
    """Load Phase 2 YAML configuration, resolving relative paths against project root."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "phase2.yaml"
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    enc = dict(raw["encoder"])
    enc["artifacts_dir"] = _resolve_path(enc["artifacts_dir"])

    llm = dict(raw["llm"])
    llm["artifacts_dir"] = _resolve_path(llm["artifacts_dir"])

    mlf = raw["mlflow"]
    return Phase2Config(
        seed=int(raw["seed"]),
        data_dir=_resolve_path(raw["data_dir"]),
        encoder=enc,
        llm=llm,
        mlflow_tracking_uri=str(mlf["tracking_uri"]),
        mlflow_experiment_name=str(mlf["experiment_name"]),
    )
