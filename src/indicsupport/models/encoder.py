"""Multi-task Multilingual Transformer Encoder (Intent + Urgency) with MLflow tracking."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from indicsupport.config import INTENT_LABELS, URGENCY_LABELS, Phase2Config
from indicsupport.models.baseline import evaluate_predictions

INTENT_TO_ID = {lbl: idx for idx, lbl in enumerate(INTENT_LABELS)}
ID_TO_INTENT = {idx: lbl for idx, lbl in enumerate(INTENT_LABELS)}
URGENCY_TO_ID = {lbl: idx for idx, lbl in enumerate(URGENCY_LABELS)}
ID_TO_URGENCY = {idx: lbl for idx, lbl in enumerate(URGENCY_LABELS)}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TicketDataset(Dataset):
    """PyTorch Dataset for dual-task ticket classification."""

    def __init__(self, df: pd.DataFrame, tokenizer: Any, max_length: int) -> None:
        self.texts = df["text"].tolist()
        self.intent_ids = [INTENT_TO_ID[x] for x in df["intent"]]
        self.urgency_ids = [URGENCY_TO_ID[x] for x in df["urgency"]]
        self.encodings = tokenizer(
            self.texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "intent_label": torch.tensor(self.intent_ids[idx], dtype=torch.long),
            "urgency_label": torch.tensor(self.urgency_ids[idx], dtype=torch.long),
        }


class DualHeadEncoder(nn.Module):
    """Shared Transformer encoder backbone with separate intent and urgency heads."""

    def __init__(self, model_name: str, num_intents: int = 4, num_urgencies: int = 3, dropout: float = 0.15) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name, config=self.config)
        hidden_size = self.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden_size, num_intents)
        self.urgency_head = nn.Linear(hidden_size, num_urgencies)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling over non-padding tokens gives stronger sentence representations than raw [CLS]
        mask_expanded = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(outputs.last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        pooled = self.dropout(sum_embeddings / sum_mask)
        return self.intent_head(pooled), self.urgency_head(pooled)


@torch.no_grad()
def _predict_dataset(
    model: DualHeadEncoder,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[str], list[str], list[float]]:
    model.eval()
    intent_preds: list[str] = []
    urgency_preds: list[str] = []
    confidences: list[float] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        intent_logits, urgency_logits = model(input_ids=input_ids, attention_mask=attention_mask)

        i_probs = torch.softmax(intent_logits, dim=-1)
        u_probs = torch.softmax(urgency_logits, dim=-1)

        i_conf, i_idx = torch.max(i_probs, dim=-1)
        u_conf, u_idx = torch.max(u_probs, dim=-1)

        for idx_i, idx_u, ci, cu in zip(i_idx.cpu().tolist(), u_idx.cpu().tolist(), i_conf.cpu().tolist(), u_conf.cpu().tolist()):
            intent_preds.append(ID_TO_INTENT[idx_i])
            urgency_preds.append(ID_TO_URGENCY[idx_u])
            confidences.append(round(min(ci, cu), 4))

    return intent_preds, urgency_preds, confidences


@torch.no_grad()
def _benchmark_latency(
    model: DualHeadEncoder,
    tokenizer: Any,
    texts: list[str],
    max_length: int,
    device: torch.device,
    limit: int = 100,
) -> dict[str, float]:
    model.eval()
    sample = texts[:limit]
    if not sample:
        return {"latency_mean_ms": 0.0, "latency_p50_ms": 0.0, "latency_p95_ms": 0.0}

    # Warm-up
    enc = tokenizer(sample[0], truncation=True, max_length=max_length, return_tensors="pt").to(device)
    _ = model(enc["input_ids"], enc["attention_mask"])

    latencies: list[float] = []
    for txt in sample:
        t0 = time.perf_counter()
        enc = tokenizer(txt, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        _ = model(enc["input_ids"], enc["attention_mask"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies, dtype=float)
    return {
        "latency_mean_ms": float(np.mean(arr)),
        "latency_p50_ms": float(np.percentile(arr, 50)),
        "latency_p95_ms": float(np.percentile(arr, 95)),
    }


def train_and_log_encoder(
    cfg: Phase2Config,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Fine-tune a shared-backbone dual-head Transformer encoder and log to MLflow."""
    _set_seed(cfg.seed)
    enc_cfg = cfg.encoder
    model_name = str(enc_cfg["model_name"])
    max_length = int(enc_cfg["max_length"])
    batch_size = int(enc_cfg["batch_size"])
    epochs = int(enc_cfg["epochs"])
    lr = float(enc_cfg["learning_rate"])
    weight_decay = float(enc_cfg["weight_decay"])
    use_fp16 = bool(enc_cfg.get("fp16", True)) and torch.cuda.is_available()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_ds = TicketDataset(train_df, tokenizer, max_length)
    val_ds = TicketDataset(val_df, tokenizer, max_length)
    test_ds = TicketDataset(test_df, tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False)

    model = DualHeadEncoder(model_name=model_name).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * float(enc_cfg.get("warmup_ratio", 0.1)))
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    artifacts_dir = Path(enc_cfg["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    mlflow_db_path = Path(cfg.mlflow_tracking_uri.replace("sqlite:///", ""))
    if not mlflow_db_path.is_absolute():
        mlflow_db_path = cfg.data_dir.parents[1] / mlflow_db_path
    mlflow_db_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path.as_posix()}")
    mlflow.set_experiment(cfg.mlflow_experiment_name)

    best_val_score = -1.0
    best_weights_path = artifacts_dir / "encoder_best.pt"

    with mlflow.start_run(run_name=f"encoder_{model_name.split('/')[-1]}") as run:
        mlflow.log_params(
            {
                "model_name": model_name,
                "max_length": max_length,
                "batch_size": batch_size,
                "epochs": epochs,
                "learning_rate": lr,
                "weight_decay": weight_decay,
                "fp16": use_fp16,
                "device": str(device),
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "test_rows": len(test_df),
                "seed": cfg.seed,
            }
        )

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                intent_labels = batch["intent_label"].to(device)
                urgency_labels = batch["urgency_label"].to(device)

                with torch.amp.autocast("cuda", enabled=use_fp16):
                    intent_logits, urgency_logits = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(intent_logits, intent_labels) + criterion(urgency_logits, urgency_labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                running_loss += float(loss.item())

            avg_loss = running_loss / max(1, len(train_loader))
            val_i, val_u, _ = _predict_dataset(model, val_loader, device)
            val_metrics = {}
            val_metrics.update(evaluate_predictions(val_df["intent"], val_i, INTENT_LABELS, prefix="val_intent_"))
            val_metrics.update(evaluate_predictions(val_df["urgency"], val_u, URGENCY_LABELS, prefix="val_urgency_"))
            val_metrics["train_loss"] = avg_loss

            mlflow.log_metrics(val_metrics, step=epoch)
            combined = 0.5 * (val_metrics["val_intent_macro_f1"] + val_metrics["val_urgency_macro_f1"])
            print(
                f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | "
                f"val_intent_f1={val_metrics['val_intent_macro_f1']:.4f} | "
                f"val_urgency_f1={val_metrics['val_urgency_macro_f1']:.4f}"
            )
            if combined > best_val_score:
                best_val_score = combined
                torch.save(model.state_dict(), best_weights_path)

        # Load best checkpoint and evaluate on test set
        model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
        tokenizer.save_pretrained(artifacts_dir / "tokenizer")

        test_i, test_u, _ = _predict_dataset(model, test_loader, device)
        test_metrics: dict[str, float] = {}
        test_metrics.update(
            evaluate_predictions(test_df["intent"], test_i, INTENT_LABELS, languages=test_df["language"], prefix="test_intent_")
        )
        test_metrics.update(
            evaluate_predictions(test_df["urgency"], test_u, URGENCY_LABELS, languages=test_df["language"], prefix="test_urgency_")
        )
        test_metrics.update(_benchmark_latency(model, tokenizer, test_df["text"].tolist(), max_length, device))

        metrics_path = artifacts_dir / "encoder_metrics.json"
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(test_metrics, f, indent=2)

        mlflow.log_metrics(test_metrics)
        mlflow.log_artifact(str(metrics_path))
        run_id = run.info.run_id

    return {
        "model_name": model_name,
        "mlflow_run_id": run_id,
        "checkpoint_path": str(best_weights_path),
        "metrics": test_metrics,
    }
