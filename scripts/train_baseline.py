"""CLI script to train Phase 1 TF-IDF baselines and log results to MLflow."""

from __future__ import annotations

import argparse
import pandas as pd

from indicsupport.config import load_phase1_config
from indicsupport.models import train_and_log_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 1 TF-IDF baselines.")
    parser.add_argument("--config", type=str, default=None, help="Path to phase1.yaml")
    args = parser.parse_args()

    cfg = load_phase1_config(args.config)
    train_df = pd.read_csv(cfg.output_dir / "train.csv")
    val_df = pd.read_csv(cfg.output_dir / "val.csv")
    test_df = pd.read_csv(cfg.output_dir / "test.csv")

    results = train_and_log_baseline(cfg, train_df, val_df, test_df)
    for res in results:
        m = res["metrics"]
        print(f"\n=== {res['model_name']} (MLflow run: {res['mlflow_run_id']}) ===")
        print(
            f"  Test Intent  -> Acc: {m['test_intent_accuracy']:.4f} | Macro-F1: {m['test_intent_macro_f1']:.4f}"
        )
        print(
            f"  Test Urgency -> Acc: {m['test_urgency_accuracy']:.4f} | Macro-F1: {m['test_urgency_macro_f1']:.4f}"
        )
        print(
            f"  CPU Latency  -> P50: {m['latency_p50_ms']:.2f} ms | P95: {m['latency_p95_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()
