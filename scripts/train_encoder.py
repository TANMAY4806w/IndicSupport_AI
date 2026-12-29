"""CLI script to fine-tune the Phase 2 multi-task multilingual encoder and log to MLflow."""

from __future__ import annotations

import argparse
import pandas as pd

from indicsupport.config import load_phase2_config
from indicsupport.models.encoder import train_and_log_encoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 Dual-Head Multilingual Encoder.")
    parser.add_argument("--config", type=str, default=None, help="Path to phase2.yaml")
    args = parser.parse_args()

    cfg = load_phase2_config(args.config)
    train_df = pd.read_csv(cfg.data_dir / "train.csv")
    val_df = pd.read_csv(cfg.data_dir / "val.csv")
    test_df = pd.read_csv(cfg.data_dir / "test.csv")

    res = train_and_log_encoder(cfg, train_df, val_df, test_df)
    m = res["metrics"]
    print(f"\n=== {res['model_name']} (MLflow run: {res['mlflow_run_id']}) ===")
    print(f"  Test Intent  -> Acc: {m['test_intent_accuracy']:.4f} | Macro-F1: {m['test_intent_macro_f1']:.4f}")
    print(f"  Test Urgency -> Acc: {m['test_urgency_accuracy']:.4f} | Macro-F1: {m['test_urgency_macro_f1']:.4f}")
    print(f"  Latency      -> P50: {m['latency_p50_ms']:.2f} ms | P95: {m['latency_p95_ms']:.2f} ms")


if __name__ == "__main__":
    main()
