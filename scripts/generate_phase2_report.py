"""Generate a unified Phase 1 vs Phase 2 model comparison report from saved artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from indicsupport.config import PROJECT_ROOT


def main() -> None:
    art = PROJECT_ROOT / "artifacts"
    rows = []

    p1_path = art / "phase1_baseline" / "baseline_summary.json"
    if p1_path.exists():
        for entry in json.loads(p1_path.read_text(encoding="utf-8")):
            m = entry["metrics"]
            rows.append(
                {
                    "model": entry["model_name"],
                    "intent_acc": m["test_intent_accuracy"],
                    "intent_f1": m["test_intent_macro_f1"],
                    "urgency_acc": m["test_urgency_accuracy"],
                    "urgency_f1": m["test_urgency_macro_f1"],
                    "p50_ms": m["latency_p50_ms"],
                    "p95_ms": m["latency_p95_ms"],
                }
            )

    mapping = [
        ("distilbert_mbert_encoder", art / "phase2_encoder" / "encoder_metrics.json"),
        ("qwen2.5_0.5b_zeroshot", art / "phase2_llm" / "zeroshot_metrics.json"),
        ("qwen2.5_0.5b_lora", art / "phase2_llm" / "lora_metrics.json"),
    ]
    for name, path in mapping:
        if path.exists():
            m = json.loads(path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "model": name,
                    "intent_acc": m["test_intent_accuracy"],
                    "intent_f1": m["test_intent_macro_f1"],
                    "urgency_acc": m["test_urgency_accuracy"],
                    "urgency_f1": m["test_urgency_macro_f1"],
                    "p50_ms": m["latency_p50_ms"],
                    "p95_ms": m["latency_p95_ms"],
                }
            )

    out_path = art / "phase2_comparison.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n| Model | Intent Acc | Intent F1 | Urgency Acc | Urgency F1 | P50 (ms) | P95 (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| `{r['model']}` | `{r['intent_acc']:.4f}` | `{r['intent_f1']:.4f}` | "
            f"`{r['urgency_acc']:.4f}` | `{r['urgency_f1']:.4f}` | `{r['p50_ms']:.2f}` | `{r['p95_ms']:.2f}` |"
        )


if __name__ == "__main__":
    main()
