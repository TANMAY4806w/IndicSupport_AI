"""Export DualHeadEncoder to ONNX, apply INT8 dynamic quantization, and benchmark CPU latency."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer

from indicsupport.config import INTENT_LABELS, URGENCY_LABELS, Phase2Config
from indicsupport.models.baseline import evaluate_predictions
from indicsupport.models.encoder import ID_TO_INTENT, ID_TO_URGENCY, DualHeadEncoder


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def export_encoder_to_onnx(
    cfg: Phase2Config,
    onnx_dir: Path,
) -> dict[str, Path]:
    """Export trained DualHeadEncoder checkpoint to ONNX FP32 and INT8 quantized models."""
    enc_cfg = cfg.encoder
    model_name = str(enc_cfg["model_name"])
    artifacts_dir = Path(enc_cfg["artifacts_dir"])
    ckpt_path = artifacts_dir / "encoder_best.pt"
    tok_dir = artifacts_dir / "tokenizer"

    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = onnx_dir / "indicsupport_encoder.onnx"
    int8_path = onnx_dir / "indicsupport_encoder_int8.onnx"

    tokenizer = AutoTokenizer.from_pretrained(tok_dir if tok_dir.exists() else model_name)
    model = DualHeadEncoder(model_name=model_name)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()

    dummy = tokenizer(
        "Mera ₹499 UPI se kat gaya par order confirm nahi hua",
        truncation=True,
        padding="max_length",
        max_length=int(enc_cfg["max_length"]),
        return_tensors="pt",
    )

    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["intent_logits", "urgency_logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "intent_logits": {0: "batch_size"},
            "urgency_logits": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    return {"fp32": fp32_path, "int8": int8_path, "tokenizer": tok_dir}


def _eval_onnx_session(
    onnx_path: Path,
    tokenizer: Any,
    test_df: pd.DataFrame,
    max_length: int,
    latency_limit: int = 100,
) -> dict[str, float]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    texts = test_df["text"].tolist()
    pred_i: list[str] = []
    pred_u: list[str] = []

    for txt in texts:
        enc = tokenizer(txt, truncation=True, max_length=max_length, return_tensors="np")
        i_logits, u_logits = session.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )
        pred_i.append(ID_TO_INTENT[int(np.argmax(_softmax(i_logits), axis=-1)[0])])
        pred_u.append(ID_TO_URGENCY[int(np.argmax(_softmax(u_logits), axis=-1)[0])])

    # Warm-up + latency benchmark
    warm = tokenizer(texts[0], truncation=True, max_length=max_length, return_tensors="np")
    session.run(
        None,
        {"input_ids": warm["input_ids"].astype(np.int64), "attention_mask": warm["attention_mask"].astype(np.int64)},
    )
    latencies: list[float] = []
    for txt in texts[:latency_limit]:
        t0 = time.perf_counter()
        enc = tokenizer(txt, truncation=True, max_length=max_length, return_tensors="np")
        session.run(
            None,
            {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)},
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies, dtype=float)
    metrics: dict[str, float] = {}
    metrics.update(evaluate_predictions(test_df["intent"], pred_i, INTENT_LABELS, prefix="test_intent_"))
    metrics.update(evaluate_predictions(test_df["urgency"], pred_u, URGENCY_LABELS, prefix="test_urgency_"))
    metrics["cpu_latency_mean_ms"] = float(np.mean(arr))
    metrics["cpu_latency_p50_ms"] = float(np.percentile(arr, 50))
    metrics["cpu_latency_p95_ms"] = float(np.percentile(arr, 95))
    metrics["model_size_mb"] = float(onnx_path.stat().st_size / (1024 * 1024))
    return metrics


@torch.no_grad()
def _eval_pytorch_cpu(
    cfg: Phase2Config,
    tokenizer: Any,
    test_df: pd.DataFrame,
    latency_limit: int = 100,
) -> dict[str, float]:
    enc_cfg = cfg.encoder
    model_name = str(enc_cfg["model_name"])
    ckpt_path = Path(enc_cfg["artifacts_dir"]) / "encoder_best.pt"
    max_length = int(enc_cfg["max_length"])

    model = DualHeadEncoder(model_name=model_name)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()

    texts = test_df["text"].tolist()
    pred_i: list[str] = []
    pred_u: list[str] = []
    for txt in texts:
        enc = tokenizer(txt, truncation=True, max_length=max_length, return_tensors="pt")
        i_log, u_log = model(enc["input_ids"], enc["attention_mask"])
        pred_i.append(ID_TO_INTENT[int(torch.argmax(i_log, dim=-1)[0])])
        pred_u.append(ID_TO_URGENCY[int(torch.argmax(u_log, dim=-1)[0])])

    warm = tokenizer(texts[0], truncation=True, max_length=max_length, return_tensors="pt")
    model(warm["input_ids"], warm["attention_mask"])

    latencies: list[float] = []
    for txt in texts[:latency_limit]:
        t0 = time.perf_counter()
        enc = tokenizer(txt, truncation=True, max_length=max_length, return_tensors="pt")
        model(enc["input_ids"], enc["attention_mask"])
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies, dtype=float)
    metrics: dict[str, float] = {}
    metrics.update(evaluate_predictions(test_df["intent"], pred_i, INTENT_LABELS, prefix="test_intent_"))
    metrics.update(evaluate_predictions(test_df["urgency"], pred_u, URGENCY_LABELS, prefix="test_urgency_"))
    metrics["cpu_latency_mean_ms"] = float(np.mean(arr))
    metrics["cpu_latency_p50_ms"] = float(np.percentile(arr, 50))
    metrics["cpu_latency_p95_ms"] = float(np.percentile(arr, 95))
    metrics["model_size_mb"] = float(ckpt_path.stat().st_size / (1024 * 1024))
    return metrics


def export_and_benchmark(cfg: Phase2Config, test_df: pd.DataFrame, onnx_dir: Path) -> dict[str, Any]:
    """Export encoder to ONNX FP32/INT8, benchmark CPU vs PyTorch, and log to MLflow."""
    paths = export_encoder_to_onnx(cfg, onnx_dir)
    tokenizer = AutoTokenizer.from_pretrained(paths["tokenizer"])
    max_length = int(cfg.encoder["max_length"])

    pt_metrics = _eval_pytorch_cpu(cfg, tokenizer, test_df)
    fp32_metrics = _eval_onnx_session(paths["fp32"], tokenizer, test_df, max_length)
    int8_metrics = _eval_onnx_session(paths["int8"], tokenizer, test_df, max_length)

    summary = {
        "pytorch_cpu": pt_metrics,
        "onnx_fp32_cpu": fp32_metrics,
        "onnx_int8_cpu": int8_metrics,
    }
    bench_path = onnx_dir / "onnx_benchmark.json"
    bench_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    mlflow_db_path = Path(cfg.mlflow_tracking_uri.replace("sqlite:///", ""))
    if not mlflow_db_path.is_absolute():
        mlflow_db_path = cfg.data_dir.parents[1] / mlflow_db_path
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path.as_posix()}")
    mlflow.set_experiment("indicsupport-phase3-onnx")

    for variant, m in summary.items():
        with mlflow.start_run(run_name=variant):
            mlflow.log_metrics(m)
            mlflow.log_artifact(str(bench_path))

    return summary
