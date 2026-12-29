"""CLI script to benchmark zero-shot Small LLM and run LoRA fine-tuning with MLflow."""

from __future__ import annotations

import argparse
import pandas as pd

from indicsupport.config import load_phase2_config
from indicsupport.models.llm import run_zero_shot_and_lora_llm


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 Zero-Shot & LoRA LLM pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to phase2.yaml")
    args = parser.parse_args()

    cfg = load_phase2_config(args.config)
    train_df = pd.read_csv(cfg.data_dir / "train.csv")
    test_df = pd.read_csv(cfg.data_dir / "test.csv")

    res = run_zero_shot_and_lora_llm(cfg, train_df, test_df)
    for stage in ("zero_shot", "lora"):
        m = res[stage]["metrics"]
        print(f"\n=== LLM {stage.upper()} (MLflow run: {res[stage]['mlflow_run_id']}) ===")
        print(f"  Test Intent  -> Acc: {m['test_intent_accuracy']:.4f} | Macro-F1: {m['test_intent_macro_f1']:.4f}")
        print(f"  Test Urgency -> Acc: {m['test_urgency_accuracy']:.4f} | Macro-F1: {m['test_urgency_macro_f1']:.4f}")
        print(f"  JSON Valid   -> {m['json_parse_rate']:.2%} | P50 Latency: {m['latency_p50_ms']:.2f} ms")


if __name__ == "__main__":
    main()
