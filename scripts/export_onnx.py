"""CLI script to export DualHeadEncoder to ONNX FP32 & INT8 and benchmark CPU latency."""

from __future__ import annotations

import argparse
import pandas as pd

from indicsupport.config import PROJECT_ROOT, load_phase2_config
from indicsupport.models.onnx_export import export_and_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Phase 2 encoder to ONNX and benchmark CPU latency.")
    parser.add_argument("--config", type=str, default=None, help="Path to phase2.yaml")
    args = parser.parse_args()

    cfg = load_phase2_config(args.config)
    test_df = pd.read_csv(cfg.data_dir / "test.csv")
    onnx_dir = PROJECT_ROOT / "artifacts" / "phase3_onnx"

    summary = export_and_benchmark(cfg, test_df, onnx_dir)
    print("\n| Runtime | Size (MB) | Intent F1 | Urgency F1 | CPU P50 (ms) | CPU P95 (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for name, m in summary.items():
        print(
            f"| `{name}` | `{m['model_size_mb']:.1f}` | `{m['test_intent_macro_f1']:.4f}` | "
            f"`{m['test_urgency_macro_f1']:.4f}` | `{m['cpu_latency_p50_ms']:.2f}` | `{m['cpu_latency_p95_ms']:.2f}` |"
        )


if __name__ == "__main__":
    main()
