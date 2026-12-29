"""Zero-shot & LoRA fine-tuning for Small LLM (Qwen2.5-0.5B-Instruct) with MLflow tracking."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from indicsupport.config import INTENT_LABELS, URGENCY_LABELS, Phase2Config
from indicsupport.models.baseline import evaluate_predictions

SYSTEM_PROMPT = (
    "You are a customer support ticket classifier for Hindi, Marathi, and Hinglish tickets. "
    "Respond ONLY with valid JSON containing two keys: "
    '"intent" (one of: billing, technical, complaint, general) and '
    '"urgency" (one of: low, medium, high).'
)


def _format_prompt(text: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nTicket: {text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _format_target(intent: str, urgency: str) -> str:
    return json.dumps({"intent": intent, "urgency": urgency}) + "<|im_end|>"


def _parse_llm_output(raw: str) -> tuple[str, str, bool]:
    """Extract (intent, urgency, valid_json) from generated text with safe fallbacks."""
    valid_json = False
    intent = "general"
    urgency = "medium"

    match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            cand_i = str(obj.get("intent", "")).strip().lower()
            cand_u = str(obj.get("urgency", "")).strip().lower()
            if cand_i in INTENT_LABELS and cand_u in URGENCY_LABELS:
                return cand_i, cand_u, True
        except json.JSONDecodeError:
            pass

    lower = raw.lower()
    for lbl in INTENT_LABELS:
        if lbl in lower:
            intent = lbl
            break
    for lbl in URGENCY_LABELS:
        if lbl in lower:
            urgency = lbl
            break
    return intent, urgency, valid_json


class CausalSFTDataset(Dataset):
    """Instruction-tuning dataset that masks prompt tokens (-100) from loss."""

    def __init__(self, df: pd.DataFrame, tokenizer: Any, max_length: int) -> None:
        self.samples: list[dict[str, torch.Tensor]] = []
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        for _, row in df.iterrows():
            prompt = _format_prompt(str(row["text"]))
            target = _format_target(str(row["intent"]), str(row["urgency"]))

            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]

            input_ids = (prompt_ids + target_ids)[:max_length]
            labels = ([-100] * len(prompt_ids) + target_ids)[:max_length]
            attn_mask = [1] * len(input_ids)

            pad_len = max_length - len(input_ids)
            if pad_len > 0:
                input_ids = input_ids + [pad_id] * pad_len
                labels = labels + [-100] * pad_len
                attn_mask = attn_mask + [0] * pad_len

            self.samples.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


@torch.no_grad()
def evaluate_llm_generation(
    model: Any,
    tokenizer: Any,
    eval_df: pd.DataFrame,
    device: torch.device,
) -> dict[str, float]:
    """Run greedy generation on eval_df and compute classification + JSON compliance metrics."""
    model.eval()
    pred_intents: list[str] = []
    pred_urgencies: list[str] = []
    valid_count = 0
    latencies: list[float] = []

    for txt in eval_df["text"].tolist():
        prompt = _format_prompt(txt)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        t0 = time.perf_counter()
        out_ids = model.generate(
            **inputs,
            max_new_tokens=36,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        raw_out = tokenizer.decode(gen_ids, skip_special_tokens=True)
        p_i, p_u, is_valid = _parse_llm_output(raw_out)
        pred_intents.append(p_i)
        pred_urgencies.append(p_u)
        if is_valid:
            valid_count += 1

    metrics: dict[str, float] = {}
    metrics.update(
        evaluate_predictions(
            eval_df["intent"],
            pred_intents,
            INTENT_LABELS,
            languages=eval_df["language"],
            prefix="test_intent_",
        )
    )
    metrics.update(
        evaluate_predictions(
            eval_df["urgency"],
            pred_urgencies,
            URGENCY_LABELS,
            languages=eval_df["language"],
            prefix="test_urgency_",
        )
    )
    arr = np.asarray(latencies, dtype=float)
    metrics["json_parse_rate"] = float(valid_count / max(1, len(eval_df)))
    metrics["latency_mean_ms"] = float(np.mean(arr))
    metrics["latency_p50_ms"] = float(np.percentile(arr, 50))
    metrics["latency_p95_ms"] = float(np.percentile(arr, 95))
    return metrics


def run_zero_shot_and_lora_llm(
    cfg: Phase2Config,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Benchmark zero-shot base LLM, then LoRA fine-tune and log both runs to MLflow."""
    llm_cfg = cfg.llm
    model_name = str(llm_cfg["model_name"])
    max_length = int(llm_cfg["max_length"])
    batch_size = int(llm_cfg["batch_size"])
    grad_accum = int(llm_cfg["grad_accum_steps"])
    epochs = int(llm_cfg["epochs"])
    lr = float(llm_cfg["learning_rate"])
    eval_limit = int(llm_cfg.get("zero_shot_eval_limit", 120))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    eval_slice = test_df.head(eval_limit).reset_index(drop=True)

    artifacts_dir = Path(llm_cfg["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    mlflow_db_path = Path(cfg.mlflow_tracking_uri.replace("sqlite:///", ""))
    if not mlflow_db_path.is_absolute():
        mlflow_db_path = cfg.data_dir.parents[1] / mlflow_db_path
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path.as_posix()}")
    mlflow.set_experiment(cfg.mlflow_experiment_name)

    # 1. Zero-shot base LLM benchmark
    base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    zs_metrics = evaluate_llm_generation(base_model, tokenizer, eval_slice, device)
    zs_path = artifacts_dir / "zeroshot_metrics.json"
    with zs_path.open("w", encoding="utf-8") as f:
        json.dump(zs_metrics, f, indent=2)

    with mlflow.start_run(run_name=f"llm_zeroshot_{model_name.split('/')[-1]}") as zs_run:
        mlflow.log_params({"model_name": model_name, "mode": "zero_shot", "eval_rows": len(eval_slice)})
        mlflow.log_metrics(zs_metrics)
        mlflow.log_artifact(str(zs_path))
        zs_run_id = zs_run.info.run_id

    print(
        f"Zero-Shot {model_name} | Intent F1: {zs_metrics['test_intent_macro_f1']:.4f} | "
        f"Urgency F1: {zs_metrics['test_urgency_macro_f1']:.4f} | "
        f"JSON Rate: {zs_metrics['json_parse_rate']:.2%} | P50: {zs_metrics['latency_p50_ms']:.1f} ms"
    )

    # 2. LoRA fine-tuning
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(llm_cfg["lora_r"]),
        lora_alpha=int(llm_cfg["lora_alpha"]),
        lora_dropout=float(llm_cfg["lora_dropout"]),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    lora_model = get_peft_model(base_model, lora_config)
    lora_model.print_trainable_parameters()

    train_ds = CausalSFTDataset(train_df, tokenizer, max_length)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(lora_model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(train_loader) // grad_accum) * epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    adapter_dir = artifacts_dir / "lora_adapter"

    with mlflow.start_run(run_name=f"llm_lora_{model_name.split('/')[-1]}") as lora_run:
        mlflow.log_params(
            {
                "model_name": model_name,
                "mode": "lora_sft",
                "lora_r": llm_cfg["lora_r"],
                "lora_alpha": llm_cfg["lora_alpha"],
                "epochs": epochs,
                "batch_size": batch_size,
                "grad_accum_steps": grad_accum,
                "learning_rate": lr,
                "train_rows": len(train_df),
                "eval_rows": len(eval_slice),
            }
        )

        for epoch in range(1, epochs + 1):
            lora_model.train()
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)

            for step_idx, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = lora_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / grad_accum
                loss.backward()
                running_loss += float(outputs.loss.item())

                if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(lora_model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            avg_loss = running_loss / max(1, len(train_loader))
            mlflow.log_metric("train_loss", avg_loss, step=epoch)
            print(f"LoRA Epoch {epoch}/{epochs} | train_loss={avg_loss:.4f}")

        lora_model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)

        lora_metrics = evaluate_llm_generation(lora_model, tokenizer, eval_slice, device)
        lora_path = artifacts_dir / "lora_metrics.json"
        with lora_path.open("w", encoding="utf-8") as f:
            json.dump(lora_metrics, f, indent=2)

        mlflow.log_metrics(lora_metrics)
        mlflow.log_artifact(str(lora_path))
        lora_run_id = lora_run.info.run_id

    return {
        "zero_shot": {"mlflow_run_id": zs_run_id, "metrics": zs_metrics},
        "lora": {"mlflow_run_id": lora_run_id, "adapter_dir": str(adapter_dir), "metrics": lora_metrics},
    }
