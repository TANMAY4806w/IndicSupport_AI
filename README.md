# IndicSupport AI

> **Multilingual (Hindi / Marathi / Hinglish) Support Ticket Intent & Urgency Classifier**  
> Fine-tuned small LLM (LoRA / QLoRA) benchmarked against a Scikit-Learn TF-IDF baseline and zero-shot base LLM, tracked in MLflow, exported to ONNX, and served via FastAPI + Docker.

---

## Architecture

```mermaid
flowchart LR
    D["1,500-3,000 Labeled Tickets (HI/MR/Hinglish)"] --> B["Scikit-Learn TF-IDF Baseline"]
    D --> F["LoRA / QLoRA Fine-Tuning (Llama 3.2 / Phi-3)"]
    B --> M["MLflow / W&B Experiment Tracking & Eval Table"]
    F --> M
    F --> O["ONNX Export & Latency Benchmark"]
    O --> A["FastAPI (POST /classify) + Docker"]
```

---

## Tech Stack
* **Language:** Python 3.11+
* **Deep Learning & Fine-Tuning:** PyTorch, Hugging Face (`transformers`, `peft`, `bitsandbytes`, `datasets`), Indic Encoders (`IndicBERT` / `XLM-RoBERTa`) & Small LLMs (`Llama 3.2 1B/3B` / `Phi-3`)
* **Baseline & Metrics:** Scikit-Learn (TF-IDF + Logistic Regression / SVM), Accuracy, Macro-F1, Per-Class F1
* **Experiment Tracking:** MLflow
* **Optimization & Serving:** ONNX Runtime, FastAPI, Pydantic v2, Docker

---

## Documentation
* [Dataset Methodology & Architecture Rationale](docs/DATASET_METHODOLOGY.md) — Public seed sources, hybrid HI/MR/Hinglish strategy, leakage rules, and Encoder vs. LLM trade-offs.
* [Build Plan](BUILD_PLAN.md) — Phased execution roadmap.

---

## API Contract (`POST /classify`)
* **Input:** `{"text": "Mera payment kat gaya par order confirm nahi hua"}`
* **Output:** `{"intent": "billing", "urgency": "high", "confidence": 0.94, "latency_ms": 28.4}`

---

## Deliverable Checklist
- [ ] `1,500–3,000` labeled tickets (Hindi / Marathi / Hinglish — real + synthetic mix)
- [ ] `scikit-learn` TF-IDF baseline built and scored
- [ ] LoRA / QLoRA fine-tuning completed (`Llama 3.2 1B/3B` or `Phi-3`)
- [ ] All runs tracked in MLflow / W&B
- [ ] Before/after comparison table (Baseline vs Base LLM vs Fine-Tuned vs ONNX)
- [ ] ONNX-exported model + latency benchmark
- [ ] FastAPI `POST /classify` endpoint + Pytest suite
- [ ] `Dockerfile` + `docker-compose.yml` + live deployment
- [ ] `README.md` with metrics table + architecture diagram + demo video
